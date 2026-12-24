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


def _simulate(root):
    example = Path(__file__).resolve().parents[1] / "examples" / "offline" / "attention.py"
    spec = read_case(example.with_suffix(".json"))
    for name, length in (("q", 256), ("k", 384), ("v", 384)):
        spec["inputs"][name]["shape"] = [length, 128]
    spec["target"].update(aic=1, aiv=2)
    args = SimpleNamespace(out=root, source=example, spec=root.parent / "spec.json", seed=950,
                           batches=24, rounds=1, device="fixture", frequency="fixed")
    plan.save(args.spec, spec)
    meta = dict(runtime_soc="Ascend950DT_fixture", backend="pto", aic=1, aiv=2,
                torch="fixture", torch_npu="fixture", tilelang="fixture")
    scale = plan.load(args.source, args.spec)["scale"]
    outputs = {}
    last = None

    def compile_one(variant, backend):
        source = SOURCE.replace(SYMBOL, variant["symbol"])

        def kernel(q, k, v, out):
            nonlocal last
            last = variant["id"]
            # Event replay uses identical inputs many times. Keep both seeds distinct.
            key = (variant["width"], q.tobytes(), k.tobytes(), v.tobytes())
            if key not in outputs:
                outputs[key] = _online(q, k, v, variant["width"], scale)
            out[:] = outputs[key]
            if last == 1:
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
                               elapsed_time=lambda _: runtime.REPEATS * 0.02 / (last + 1))

    def launch(folder, label, argv):
        index = int(argv[-1]) if label.startswith("profile-") else None
        config = argv[-2] if index is not None else argv[-1]
        design = plan.load(args.source, args.spec)
        if config != "config.json":
            design, _, _, _ = feedback.reconstruct(folder, design, read_case(folder / "config.json"),
                                                    pipeline.diagnostic, exploratory=config == feedback.EXPLORATION)
        explore = label == "explore"
        runtime.execute(folder / "explore" if explore else folder, read_case(folder / config),
                        design, index, explore=explore)
        if index is not None:
            profile(Path(argv[argv.index("--output") + 1]), design["variants"][index])

    npu = SimpleNamespace(Stream=lambda: SimpleNamespace(synchronize=lambda: None), stream=nullcontext, Event=event)
    torch = SimpleNamespace(npu=npu, float32=np.float32, from_numpy=lambda x: x.view(HostTensor),
                            full=lambda *a, **kw: np.full(*a, **kw).view(HostTensor))
    with (patch.dict(sys.modules, torch=torch), patch.dict("os.environ", TILELANG_DEFAULT_TARGET="pto"),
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
