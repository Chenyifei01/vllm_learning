"""Replay synthetic Softmax trials through the real pipeline and acceptance checks."""
import io
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ascend950_agent.judge import read_case
from ascend950_agent.tests.test_tl_replay import changed, profile
from ascend950_agent.tl import pipeline, runtime
from ascend950_agent.tl.plan import expand, save, signature
from ascend950_agent.tl.replay import replay


class HostTensor(np.ndarray):
    """Minimal NumPy storage for exercising runtime.Buffers without an NPU."""
    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def npu(self):
        return self.copy()

    def copy_(self, x):
        self[:] = x

    fill_ = np.ndarray.fill


def simulate(root, row_failure=False, new_bottleneck=False):
    source, spec = root.parent / "softmax.py", root.parent / "spec.json"
    source.write_text("def golden(x): return x.softmax(-1)\n", encoding="utf-8")
    save(spec, dict(operator="Softmax", inputs={"x": dict(shape=[8, 64], dtype="fp32")},
                    target=dict(soc="Ascend950DT", aiv=1, ub_budget_bytes=8192)))
    args = SimpleNamespace(out=root, source=source, spec=spec, seed=2**32 - 1, batches=24,
                           rounds=1, device="fixture", frequency="fixed")
    meta = dict(runtime_soc="Ascend950DT_fixture", backend="ascend", aiv=1,
                torch="fixture", torch_npu="fixture", tilelang="fixture")
    state = SimpleNamespace(winner=None, last=None)

    def compile_one(v, backend):
        def kernel(x, out):
            state.last = v["id"]
            values = x.numpy().reshape(8, 64).astype(np.float64)
            numer = np.exp(values - values.max(axis=1, keepdims=True))
            out[:] = (numer / numer.sum(axis=1, keepdims=True)).ravel()
            if row_failure and v["id"] == 1:
                out[64:128] += 1e-6  # Within elementwise tolerance, excessive row mass.
        return kernel, dict(source=v["sha256"], lowered=signature(["fixture", v["id"]]),
                            target=backend, executor="fixture")

    def capture(torch, stream, kernel, buffers):
        graph = SimpleNamespace(replay=lambda: kernel(*buffers.args))
        buffers.reset(0)
        graph.replay()
        return graph, buffers.verify(0)

    def event(enable_timing):
        # Give the first new variant a deterministic advantage in synthetic timing.
        return SimpleNamespace(record=lambda: None, synchronize=lambda: None,
                               elapsed_time=lambda _: runtime.REPEATS * (0.01 if state.last == state.winner else 0.02))

    def collect(folder, design, i):
        path = folder / ("settings.json" if i else "config.json")
        cfg = read_case(path if path.exists() else folder / "explore/settings.json")
        runtime.execute(folder, cfg, design, i)
        data = profile(folder, design, i)
        if new_bottleneck and i and not path.exists():
            # The exploratory winner's vector time now dominates its input transfer.
            tables = folder / f"profile-v{i}"
            (tables / "PipeUtilization.csv").write_bytes(b"block_id,aiv_mte2_time(us),aiv_vec_time(us)\n0,2,9\n")
            data = pipeline.diagnostic(design, folder, i)
            (tables / "diagnosis.json").unlink()
            save(tables / "diagnosis.json", data)
        return data

    def tune(folder, label, argv):
        design, evidence = expand(read_case(folder / "plan.json"), read_case(folder / "profile-v0/diagnosis.json"))
        state.winner = evidence["added"][0]["id"]
        if label == "explore":
            folder = folder / "explore"
            runtime.execute(folder, read_case(folder / "settings.json"), design, None, explore=True)
        elif label == "tune":
            data = read_case(folder / f"profile-v{state.winner}/diagnosis.json")
            design, feedback = expand(design, data, state.winner)
            if feedback["added"]:
                state.winner = feedback["added"][0]["id"]
            runtime.execute(folder, read_case(folder / "settings.json"), design, None)
        else:
            raise AssertionError(f"Unexpected launch {label}")

    npu = SimpleNamespace(Stream=lambda: SimpleNamespace(synchronize=lambda: None), stream=nullcontext, Event=event)
    torch = SimpleNamespace(npu=npu, float32=np.float32, from_numpy=lambda x: x.view(HostTensor),
                            full=lambda *a, **kw: np.full(*a, **kw).view(HostTensor))
    with (patch.dict(sys.modules, torch=torch), patch.dict("os.environ", TILELANG_DEFAULT_TARGET="ascend"),
          patch.object(pipeline, "probe", return_value=meta["runtime_soc"]),
          patch.object(pipeline, "collect_profile", collect), patch.object(pipeline, "launch", tune),
          patch.object(runtime, "environment", return_value=meta), patch.object(runtime, "compile_one", compile_one),
          patch.object(runtime, "capture", capture), redirect_stdout(io.StringIO())):
        return pipeline.run(args)


@contextmanager
def changed_check(root, index, check):
    """Corrupt all copies so the row validator runs even after cross-stage consistency checks."""
    with ExitStack() as stack:
        for folder in (root, root / "explore"):
            stack.enter_context(changed(folder / "checks.json", "entries", "1", "checks", index, value=check))
            stack.enter_context(changed(folder / "check-v1.json", "checks", index, value=check))
        yield


class SoftmaxReplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "run"
        blocked = patch("subprocess.run", side_effect=AssertionError("offline only"))
        blocked.start()
        self.addCleanup(blocked.stop)

    def test_appended_winner_reconstructed_from_raw_profile(self):
        winner = simulate(self.root)
        design, result = replay(self.root)
        original = read_case(self.root / "plan.json")
        evidence = read_case(self.root / "refinement.json")
        self.assertEqual(evidence["baseline"], signature(original))
        self.assertEqual(evidence["plan"], signature(design))
        self.assertEqual(evidence["direction"], "pipeline")
        self.assertEqual(design["variants"][:winner], original["variants"])
        self.assertEqual(winner, evidence["added"][0]["id"])
        self.assertEqual(read_case(self.root / "explore/result.json")["version"], winner)
        self.assertEqual(read_case(self.root / "feedback.json")["winner"], winner)
        self.assertEqual(read_case(self.root / "feedback.json")["added"], [])
        self.assertEqual(result["version"], winner)
        self.assertEqual(result, read_case(self.root / "result.json"))
        self.assertEqual(set(result["valid"]), set(range(len(design["variants"]))))
        self.assertEqual(read_case(self.root / "final.json")["result"]["dataset"]["seed"], 0)

    def test_changed_bottleneck_adds_a_new_finalist_after_exploration(self):
        winner = simulate(self.root, new_bottleneck=True)
        design, result = replay(self.root)
        pilot = read_case(self.root / "explore/result.json")["version"]
        feedback = read_case(self.root / "feedback.json")
        self.assertEqual((feedback["winner"], feedback["direction"]), (pilot, "algorithm"))
        self.assertEqual(winner, feedback["added"][0]["id"])
        self.assertEqual(result["version"], winner)
        self.assertNotIn(winner, read_case(self.root / "explore/settings.json")["order"])
        self.assertIn(winner, result["valid"])
        self.assertEqual(design["variants"][winner]["normalize"], "reciprocal")
        with changed(self.root / "feedback.json", "added", value=[]), self.assertRaises(ValueError):
            replay(self.root)

    def test_reject_changes_to_exploration_or_feedback(self):
        winner = simulate(self.root)
        for name, keys, value in (
            ("explore/result.json", ("version",), 0),
            ("explore/result.json", ("screen",), []),
            (f"explore/screen-v{winner}.json", ("rows", 0, 1), 20.25),
            ("feedback.json", ("winner",), 0),
            (f"profile-v{winner}/PipeUtilization.csv", (), b"block_id,aiv_mte2_time(us),aiv_vec_time(us)\n0,2,9\n"),
        ):
            with self.subTest(file=name, keys=keys), changed(self.root / name, *keys, value=value):
                with self.assertRaises(ValueError):
                    replay(self.root)

    def test_reject_edited_baseline_and_appended_candidates(self):
        winner = simulate(self.root)
        for name, keys, value in (
            ("profile-v0/PipeUtilization.csv", (), b"block_id,aiv_mte2_time(us),aiv_vec_time(us)\n0,2,9\n"),
            ("profile-v0/OpBasicInfo.csv", (), b"Op Name,Block Dim,Task Duration(us)\ntl_softmax_v0_kernel,1,900\n"),
            ("refinement.json", ("added", 0, "stages"), 2),
            ("refinement.json", ("added",), []),
            ("settings.json", ("plan",), signature(read_case(self.root / "plan.json"))),
            (f"v{winner}.py", (), b"raise AssertionError('never run')\n"),
        ):
            with self.subTest(file=name, keys=keys), changed(self.root / name, *keys, value=value):
                with self.assertRaises(ValueError):
                    replay(self.root)

    def test_matching_logs_cannot_omit_or_falsify_probability_checks(self):
        simulate(self.root)
        check = read_case(self.root / "check-v1.json")["checks"][1]
        row = check.pop("row_check")
        for bad in (check, dict(check, row_check=dict(row, max_row_error=1e-4)),
                    dict(check, row_check=dict(row, invalid_rows=1, passed=False))):
            with (self.subTest(record=bad.get("row_check")), changed_check(self.root, 1, bad),
                  self.assertRaisesRegex(ValueError, "Softmax")):
                replay(self.root)
        with (changed(self.root / "final.json", "result", value=check),
              self.assertRaisesRegex(ValueError, "Softmax")):
            replay(self.root)

    def test_row_error_alone_excludes_a_candidate_from_all_timings(self):
        simulate(self.root, row_failure=True)
        _, result = replay(self.root)
        entry = read_case(self.root / "check-v1.json")
        self.assertEqual(entry["status"], "precision_error")
        failed = entry["checks"][-1]
        self.assertEqual(failed["mismatches"], 0)
        self.assertEqual(failed["row_check"]["invalid_rows"], 1)
        self.assertGreater(failed["row_check"]["max_row_error"], 1e-5)
        self.assertNotIn(1, result["valid"])
        self.assertFalse(result["complete"])
        for folder in (self.root / "explore", self.root):
            self.assertFalse((folder / "screen-v1.json").exists())
            for label in read_case(folder / "timing-digests.json"):
                self.assertNotIn(1, [i for i, us in read_case(folder / (label + ".json"))["rows"]])
        failed.pop("row_check")
        with changed_check(self.root, -1, failed), self.assertRaisesRegex(ValueError, "Softmax"):
            replay(self.root)
