"""Exercise Attention MIX evidence and replay with host tensors and synthetic events."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ascend950_agent.judge import read_case
from ascend950_agent.offline.agent import sha
from ascend950_agent.tests.test_tl_attention_pto import SEND, SOURCE, SYMBOL
from ascend950_agent.tests.test_tl_cv_replay import profile
from ascend950_agent.tests.test_tl_replay import changed
from ascend950_agent.tests.test_tl_softmax_replay import HostTensor
from ascend950_agent.tl import feedback, pipeline, plan, runtime
from ascend950_agent.tl.export import deliver, verify_export
from ascend950_agent.tl.replay import replay


def _online(q, k, v, width, scale):
    """Model FP16 rounding of the unnormalized probabilities at each KV step."""
    q, k, v = (x.numpy().reshape(-1, 128).astype(np.float32) for x in (q, k, v))
    top = np.full((len(q), 1), -np.inf, dtype=np.float32)
    mass, acc = np.zeros_like(top), np.zeros_like(q)
    for start in range(0, len(k), width):
        block = slice(start, start + width)
        scores = (q @ k[block].T) * np.float32(scale)
        peak = np.maximum(top, scores.max(axis=1, keepdims=True))
        alpha, p = np.exp(top - peak), np.exp(scores - peak)
        mass = alpha * mass + p.sum(axis=1, keepdims=True)
        acc = alpha * acc + p.astype(np.float16).astype(np.float32) @ v[block]
        top = peak
    return (acc / mass).ravel()


def _simulate(root, *, tail=False, legacy=False, fail_capture=None):
    example = Path(__file__).resolve().parents[1] / "examples" / "offline" / "attention.py"
    spec = read_case(example.with_suffix(".json"))
    m, aic = (384, 2) if tail else (256, 1)
    for name, length in (("q", m), ("k", 384), ("v", 384)):
        spec["inputs"][name]["shape"] = [length, 128]
    spec["target"].update(aic=aic, aiv=2 * aic)
    args = SimpleNamespace(out=root, source=example, spec=root.parent / "spec.json", seed=950,
                           batches=24, rounds=1, device="fixture", frequency="fixed")
    plan.save(args.spec, spec)
    meta = dict(runtime_soc="Ascend950DT_fixture", backend="pto", aic=aic, aiv=2 * aic,
                torch="fixture", torch_npu="fixture", tilelang="fixture")
    initial = plan.make(example.read_text(encoding="utf-8-sig"), spec, legacy_attention=legacy)
    scale = initial["scale"]
    outputs = {}
    last = None

    def compile_one(variant, backend):
        source = SOURCE.replace(SYMBOL, variant["symbol"])

        def kernel(q, k, v, out):
            nonlocal last
            last = variant
            # Event replay uses identical inputs many times. Keep both seeds distinct.
            key = (variant["blocks"], variant["width"], q.tobytes(), k.tobytes(), v.tobytes())
            if key not in outputs:
                if tail and variant["blocks"] == 2:
                    # An independent oracle for three query tiles on two groups.
                    values = np.full(out.shape, np.nan, dtype=np.float32)
                    for indices in ((1,), (0, 2)):
                        for tile in indices:
                            rows = slice(tile * 128**2, (tile + 1) * 128**2)
                            values[rows] = _online(q[rows], k, v, variant["width"], scale)
                    outputs[key] = values
                else:
                    outputs[key] = _online(q, k, v, variant["width"], scale)
            out[:] = outputs[key]
            if last["id"] == 1 and not tail:
                out[-1] += 1.0

        kernel.get_kernel_source = lambda: source
        return kernel, dict(source=variant["sha256"], lowered=sha(source.encode()),
                            target=backend, executor="fixture")

    def capture(torch, stream, kernel, buffers):
        graph = SimpleNamespace(replay=lambda: kernel(*buffers.args))
        buffers.reset(0)
        graph.replay()
        return graph, buffers.verify(0)

    def event(enable_timing):
        return SimpleNamespace(record=lambda: None, synchronize=lambda: None,
                               elapsed_time=lambda _: runtime.REPEATS * 0.02 / ((last["id"] + 1) * last["blocks"]))

    def launch(folder, label, argv):
        index = int(argv[-1]) if label.startswith("profile-") else None
        config = argv[-2] if index is not None else argv[-1]
        design = plan.frozen_plan(folder, read_case(folder / "config.json")["plan"])
        if config != "config.json":
            design, _, _, _ = feedback.reconstruct(folder, design, read_case(folder / "config.json"),
                                                    pipeline.diagnostic, exploratory=config == feedback.EXPLORATION)
        explore = label == "explore"
        runtime.execute(folder / "explore" if explore else folder, read_case(folder / config),
                        design, index, explore=explore)
        if index is not None:
            dest = Path(argv[argv.index("--output") + 1])
            variant = design["variants"][index]
            profile(dest, variant)
            if config == fail_capture:
                (root / f"{label}.log").write_text("private launch log", encoding="utf-8")
                path = dest / "PipeUtilization.csv"
                path.write_text(path.read_text(encoding="utf-8").replace("cube0,10,7,", "cube0,10,0,"),
                                encoding="utf-8")
            if tail and variant["blocks"] == 2:
                # N=384. Each query tile reads 224 KiB of Q/K/V and each AIV writes 32 KiB.
                path = dest / "Memory.csv"
                header, *rows = path.read_text(encoding="utf-8").splitlines()
                lines = [header]
                for row in rows:
                    fields = row.split(",")
                    count = (1, 2)[int(fields[0])]
                    if fields[1] == "cube0":
                        fields[2] = str(count * 224)
                    else:
                        fields[-1] = str(count * 32)
                    lines.append(",".join(fields))
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    npu = SimpleNamespace(Stream=lambda: SimpleNamespace(synchronize=lambda: None), stream=nullcontext, Event=event)
    torch = SimpleNamespace(npu=npu, float32=np.float32, from_numpy=lambda x: x.view(HostTensor),
                            full=lambda *a, **kw: np.full(*a, **kw).view(HostTensor))
    # Only the original planner is replaced. Workers and replay use the actual frozen digest.
    legacy_plan = patch.object(pipeline, "load", return_value=initial) if legacy else nullcontext()
    with (legacy_plan, patch.dict(sys.modules, torch=torch), patch.dict("os.environ", TILELANG_DEFAULT_TARGET="pto"),
          patch.object(pipeline, "probe", return_value=meta["runtime_soc"]), patch.object(pipeline, "launch", launch),
          patch.object(runtime, "environment", return_value=meta), patch.object(runtime, "compile_one", compile_one),
          patch.object(runtime, "capture", capture), redirect_stdout(io.StringIO())):
        return pipeline.run(args)


@contextmanager
def _matching_entries(root, i, entry):
    """Change all copies together so consistency checks alone cannot catch the edit."""
    with ExitStack() as stack:
        for folder in (root, root / "explore"):
            file = folder / f"check-v{i}.json"
            if file.exists():
                stack.enter_context(changed(file, value=json.dumps(entry).encode()))
                stack.enter_context(changed(folder / "checks.json", "entries", str(i), value=entry))
        launch = root / f"launch-v{i}.json"
        if launch.exists():
            stack.enter_context(changed(launch, "entry", value=dict(entry, checks=entry["checks"][:1])))
        yield


class AttentionReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        blocked = patch("subprocess.run", side_effect=AssertionError("offline only"))
        blocked.start()
        cls.addClassCleanup(blocked.stop)
        cls.root = Path(temp.name) / "run"
        cls.winner = _simulate(cls.root)

    def _tail_run(self, *, legacy=False):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / "run"
        winner = _simulate(root, tail=True, legacy=legacy)
        design, result = replay(root)
        self.assertEqual(result, read_case(root / "result.json"))
        self.assertEqual((result["version"], result["complete"]), (winner, True))
        self.assertEqual(result["valid"], read_case(root / "settings.json")["order"])
        self.assertEqual([t.get("passes", 1) for t in result["case"]["tensors"]], [1, 3, 3, 1])
        dest = deliver(root, design, result)
        self.assertEqual(dest.name, "selected")
        (root / "smoke.log").write_text("PASS (384, 128)\n", encoding="utf-8")
        plan.save(root / "verified.json", dict(version=winner, directory=dest.name,
                                                context_id=result["judge"]["context_id"]))
        verify_export(root, design, result)
        return root, design, winner

    def test_replay_uneven_blocks_and_reject_swapped_loads_after_rediagnosis(self):
        root, design, winner = self._tail_run()
        self.assertEqual(design["query_schedule"]["tiles_by_block"], [1, 2])
        self.assertEqual(design["variants"][winner]["blocks"], 2)
        self.assertEqual({v["blocks"] for v in design["variants"]}, {1, 2})
        pilot = read_case(root / "explore/result.json")["version"]
        for i in (0, pilot, winner):
            metrics = read_case(root / f"profile-v{i}/diagnosis.json")["metrics"]
            self.assertEqual(metrics["query_tiles_by_block"], [1, 2])
            self.assertEqual(metrics["gm_to_l1_kb"], 672)
        folder = root / f"profile-v{winner}"
        path = folder / "Memory.csv"
        swapped = path.read_bytes().replace(b"0,cube0,224,", b"0,cube0,448,").replace(
            b"1,cube0,448,", b"1,cube0,224,")
        with changed(path, value=swapped):
            invalid = pipeline.diagnostic(design, root, winner)
            self.assertIn("GM 到 L1", invalid["issue"])
            self.assertEqual(invalid["metrics"]["gm_to_l1_kb"], 672)
            with (changed(folder / "diagnosis.json", value=json.dumps(invalid).encode()),
                  self.assertRaisesRegex(ValueError, "MIX 信号异常")):
                replay(root)
        with (changed(root / "plan.json", "query_schedule", "tiles_by_block", value=[2, 1]),
              self.assertRaisesRegex(ValueError, "设计不一致")):
            replay(root)

    def test_replay_uniform_legacy_plan_only_with_original_digest(self):
        root, design, _ = self._tail_run(legacy=True)
        self.assertNotIn("query_schedule", design)
        self.assertEqual({v["blocks"] for v in design["variants"]}, {1})
        current = plan.load(root / "golden.txt", root / "spec.json")
        self.assertEqual(current["query_schedule"]["tiles_by_block"], [1, 2])
        self.assertEqual(read_case(root / "config.json")["plan"],
                         "7b1dae488ee73194f145f6054481aef3422ff3629b4b960900da1da95f4a57e4")
        for digest in ("0" * 64, plan.signature(current)):
            with (self.subTest(digest=digest), changed(root / "config.json", "plan", value=digest),
                  self.assertRaisesRegex(ValueError, "设计不一致")):
                replay(root)

    def test_rebuild_mixed_attention_with_nonzero_rounding_error(self):
        design, result = replay(self.root)
        self.assertEqual((design["kind"], design["m"], design["n"]), ("attention", 256, 384))
        self.assertEqual(result["version"], self.winner)
        self.assertEqual(result, read_case(self.root / "result.json"))
        self.assertEqual(self.winner, len(design["variants"]) - 1)
        pilot = read_case(self.root / "explore/result.json")["version"]
        self.assertTrue(design["variants"][pilot]["fused"])
        self.assertFalse(design["variants"][pilot]["reciprocal"])
        self.assertTrue(design["variants"][self.winner]["reciprocal"])
        self.assertNotIn(self.winner, read_case(self.root / feedback.EXPLORATION)["order"])
        context = result["case"]["context"]
        self.assertEqual((context["mode"], context["aic"], context["aiv"]), ("MIX", 1, 2))
        self.assertEqual((context["atol"], context["rtol"]), (plan.ATTENTION_ATOL, plan.ATTENTION_RTOL))
        self.assertEqual([t.get("passes", 1) for t in result["case"]["tensors"]], [1, 2, 2, 1])
        entry = read_case(self.root / f"check-v{self.winner}.json")
        self.assertEqual([c["dataset"]["seed"] for c in entry["checks"]], [950, 951, 950])
        for check in entry["checks"]:
            self.assertGreater(check["max_abs"], 0)
            self.assertEqual((check["atol"], check["rtol"]), (plan.ATTENTION_ATOL, plan.ATTENTION_RTOL))
        routes = entry["artifact"]["routes"]
        self.assertEqual([routes[k] for k in ("run_l1_tile", "mte_l0c_ub", "mte_ub_l1", "mte_l0c_gm")],
                         [2, 2, 2, 0])

    def test_failing_candidate_excluded_in_both_phases(self):
        _, result = replay(self.root)
        self.assertNotIn(1, result["valid"])
        for folder in (self.root, self.root / "explore"):
            entry = read_case(folder / "check-v1.json")
            self.assertEqual(entry["status"], "precision_error")
            self.assertEqual(entry["checks"][0]["first"], [255, 127])
            for label in read_case(folder / "timing-digests.json"):
                self.assertNotIn(1, [i for i, _ in read_case(folder / f"{label}.json")["rows"]])

    def test_reject_matching_check_edits_and_tolerance_drift(self):
        for key, value in (("atol", plan.ATOL), ("rtol", 2 * plan.ATTENTION_RTOL),
                           ("max_abs", 1.0), ("guards", False)):
            entry = read_case(self.root / f"check-v{self.winner}.json")
            entry["checks"][1][key] = value
            with (self.subTest(key=key), _matching_entries(self.root, self.winner, entry),
                  self.assertRaisesRegex(ValueError, "精度|保护区")):
                replay(self.root)

    def test_reject_altered_optimization_evidence(self):
        for file, key in (("refinement.json", "fused"), ("feedback.json", "reciprocal")):
            with (self.subTest(file=file), changed(self.root / file, "added", 0, key, value=False),
                  self.assertRaisesRegex(ValueError, "追加候选|二次扩展")):
                replay(self.root)

    def test_reject_broken_path_even_when_lowered_and_build_hashes_match(self):
        i = self.winner
        file = self.root / f"lowered-v{i}.txt"
        raw = file.read_bytes().replace(SEND.encode(), b"pass", 1)
        entry = read_case(self.root / f"check-v{i}.json")
        meta = read_case(self.root / "checks.json")["meta"]
        entry["artifact"]["lowered"] = sha(raw)
        entry["build"] = plan.signature([meta, entry["artifact"]]) + f"/v{i}"
        with (changed(file, value=raw), _matching_entries(self.root, i, entry),
              self.assertRaisesRegex(ValueError, "mte_ub_l1")):
            replay(self.root)

    def test_reject_mixed_profile_with_missing_aiv_even_after_rediagnosis(self):
        design, _ = replay(self.root)
        folder = self.root / f"profile-v{self.winner}"
        file = folder / "Memory.csv"
        lines = [line for line in file.read_bytes().splitlines(keepends=True) if not line.startswith(b"0,vector1,")]
        with changed(file, value=b"".join(lines)):
            bad = pipeline.diagnostic(design, self.root, self.winner)
            self.assertIn("vector1", bad["issue"])
            with (changed(folder / "diagnosis.json", value=json.dumps(bad).encode()),
                  self.assertRaises(ValueError)):
                replay(self.root)
