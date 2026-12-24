"""Exercise mixed-kernel profiling, adaptive search and replay with synthetic NPU events."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ascend950_agent.judge import read_case
from ascend950_agent.offline.agent import sha
from ascend950_agent.tests.test_tl_mix_profile import _TABLES
from ascend950_agent.tests.test_tl_pto_routes import PRE, REVERSE, SYMBOL
from ascend950_agent.tests.test_tl_replay import changed
from ascend950_agent.tests.test_tl_softmax_replay import HostTensor
from ascend950_agent.tl import feedback, pipeline, runtime
from ascend950_agent.tl.export import deliver, verify_export
from ascend950_agent.tl.plan import load, save
from ascend950_agent.tl.replay import replay


def profile(folder, v):
    """Generate one cube and two vector sub-blocks for each logical work group."""
    count = v["blocks"]
    l1 = v["gm_to_l1_bytes"] / (1024 * count)
    ub = v["gm_to_ub_bytes"] / (2048 * count)
    store = v["ub_to_gm_bytes"] / (2048 * count)
    rows = {
        "Memory": (f"{l1},0,0,NA,NA", f"NA,NA,NA,{ub},{store}"),
        "PipeUtilization": ("10,7,2,1,NA,NA,NA", "NA,NA,NA,NA,9,4,2"),
        "L2Cache": ("70,NA", "NA,60"),
    }
    for name, template in _TABLES.items():
        lines = [template.splitlines()[0]]
        if name == "OpBasicInfo":
            lines.append(f"{v['symbol']}_kernel,mix,41,{count},{2 * count},Ascend950DT")
        else:
            cube, vector = rows[name]
            for i in range(count):
                lines.extend([f"{i},cube0,{cube}", f"{i},vector0,{vector}", f"{i},vector1,{vector}"])
        (folder / f"{name}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def simulate(root):
    example = Path(__file__).resolve().parents[1] / "examples" / "offline" / "relu_matmul_relu.py"
    spec = read_case(example.with_suffix(".json"))
    spec["inputs"]["x"]["shape"] = [64, 128]
    spec["inputs"]["w"]["shape"] = [128, 128]
    spec["target"].update(aic=1, aiv=2)
    args = SimpleNamespace(out=root, source=example, spec=root.parent / "spec.json", seed=950,
                           batches=24, rounds=1, device="fixture", frequency="fixed")
    save(args.spec, spec)
    meta = dict(runtime_soc="Ascend950DT_fixture", backend="pto", aic=1, aiv=2,
                torch="fixture", torch_npu="fixture", tilelang="fixture")
    last = None

    def compile_one(v, backend):
        source = PRE.replace(SYMBOL, v["symbol"])

        def kernel(x, w, out):
            nonlocal last
            last = v["id"]
            a = np.maximum(x.numpy().reshape(64, 128), 0)
            result = np.matmul(a, w.numpy().reshape(128, 128), dtype=np.float32)
            out[:] = np.maximum(result, 0).ravel()
            if last == 1:
                out[0] = 1e-8  # Inside the usual FP32 tolerance, invalid for the exact dataset.

        kernel.get_kernel_source = lambda: source
        return kernel, dict(source=v["sha256"], lowered=sha(source.encode()), target=backend, executor="fixture")

    def capture(torch, stream, kernel, buffers):
        graph = SimpleNamespace(replay=lambda: kernel(*buffers.args))
        buffers.reset(0)
        graph.replay()
        return graph, buffers.verify(0)

    def event(enable_timing):
        # Prefer appended candidates in both phases, independent of the host clock.
        return SimpleNamespace(record=lambda: None, synchronize=lambda: None,
                               elapsed_time=lambda _: runtime.REPEATS * 0.02 / (last + 1))

    def launch(folder, label, argv):
        index = int(argv[-1]) if label.startswith("profile-") else None
        config = argv[-2] if index is not None else argv[-1]
        pilot = config == feedback.EXPLORATION
        design = load(args.source, args.spec)
        if config != "config.json":
            design, _, _, _ = feedback.reconstruct(folder, design, read_case(folder / "config.json"),
                                                    pipeline.diagnostic, exploratory=pilot)
        runtime.execute(folder / "explore" if label == "explore" else folder, read_case(folder / config),
                        design, index, explore=label == "explore")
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


class CvReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        blocked = patch("subprocess.run", side_effect=AssertionError("offline only"))
        blocked.start()
        cls.addClassCleanup(blocked.stop)
        cls.root = Path(temp.name) / "run"
        cls.winner = simulate(cls.root)

    def test_adaptive_winner_and_exact_precision_gate(self):
        design, result = replay(self.root)
        pilot = read_case(self.root / "explore/result.json")["version"]
        self.assertTrue(design["pre_relu"])
        self.assertEqual(design["variants"][pilot]["reuse"], "left")
        self.assertEqual(result["version"], self.winner)
        self.assertEqual(design["variants"][self.winner]["blocks"], 2)
        self.assertNotIn(self.winner, read_case(self.root / feedback.EXPLORATION)["order"])
        ctx = result["case"]["context"]
        self.assertEqual((ctx["mode"], ctx["aic"], ctx["aiv"], ctx["atol"], ctx["rtol"]), ("MIX", 1, 2, 0, 0))
        artifact = read_case(self.root / f"check-v{self.winner}.json")["artifact"]
        for name in ("mte_gm_ub", "mte_ub_l1", "mte_l0c_ub", "mte_ub_gm"):
            self.assertEqual(artifact["routes"][name], 1)
        self.assertEqual(artifact["routes"]["mte_l0c_gm"], 0)
        self.assertNotIn(1, result["valid"])
        for folder in (self.root, self.root / "explore"):
            failed = read_case(folder / "check-v1.json")
            self.assertEqual(failed["status"], "precision_error")
            self.assertEqual(failed["checks"][0]["mismatches"], 1)
            for name in read_case(folder / "timing-digests.json"):
                self.assertNotIn(1, [i for i, us in read_case(folder / f"{name}.json")["rows"]])
        dest = deliver(self.root, design, result)
        self.assertEqual(dest.name, "candidate")
        (self.root / "smoke.log").write_text("PASS (64, 128)\n", encoding="utf-8")
        save(self.root / "verified.json", dict(version=self.winner, directory=dest.name,
                                               context_id=result["judge"]["context_id"]))
        verify_export(self.root, design, result)

    def test_invalid_lowered_route_even_if_both_digests_are_updated(self):
        i = self.winner
        path = self.root / f"lowered-v{i}.txt"
        raw = path.read_bytes().replace(REVERSE.encode(), b"pass")
        with changed(path, value=raw):
            with self.assertRaisesRegex(ValueError, "MIX"):
                replay(self.root)
            with (changed(self.root / f"check-v{i}.json", "artifact", "lowered", value=sha(raw)),
                  changed(self.root / "checks.json", "entries", str(i), "artifact", "lowered", value=sha(raw)),
                  self.assertRaisesRegex(ValueError, "mte_ub_l1")):
                replay(self.root)

    def test_missing_counter_even_with_recomputed_diagnosis(self):
        design, _ = replay(self.root)
        folder = self.root / f"profile-v{self.winner}"
        path = folder / "Memory.csv"
        with changed(path, value=path.read_bytes().replace(b"L0C_to_GM_datas(KB)", b"missing")):
            bad = pipeline.diagnostic(design, self.root, self.winner)
            self.assertIn("L0C_to_GM", bad["issue"])
            with (changed(folder / "diagnosis.json", value=json.dumps(bad).encode()),
                  self.assertRaisesRegex(ValueError, "MIX")):
                replay(self.root)

    def test_aic_and_nonzero_error_in_matching_records_are_rejected(self):
        with (changed(self.root / "checks.json", "meta", "aic", value=2), self.assertRaisesRegex(ValueError, "AIC")):
            replay(self.root)
        i = self.winner
        for key, value in (("atol", 1e-6), ("max_abs", 1e-8), ("output", "0" * 64)):
            with (self.subTest(key=key), changed(self.root / f"check-v{i}.json", "checks", 1, key, value=value),
                  changed(self.root / "checks.json", "entries", str(i), "checks", 1, key, value=value),
                  self.assertRaisesRegex(ValueError, "精度|参考摘要")):
                replay(self.root)
