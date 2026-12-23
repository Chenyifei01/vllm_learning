"""Local pointwise protocol tests. All synthetic evidence stays in temporary directories."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ascend950_agent.judge import read_case
from ascend950_agent.offline import board


SOURCE = "def golden(x, y): return x.square() + x * y"
SIZE = 13 * 64


def spec(budget=3072, size=SIZE, inputs="xy"):
    return dict(operator="Fixture", inputs={k: dict(shape=[size], dtype="fp32") for k in inputs},
                target=dict(soc="Ascend950DT", aiv=2, ub_budget_bytes=budget))


class PointwiseTests(unittest.TestCase):
    def test_bundle_isolates_variants_and_respects_budget(self):
        for names in ("x", "xy", "xyz", "xyzw"):
            source = f"def golden({', '.join(names)}): return x * {' + '.join(names)}"
            for buffers in (1, 2):
                budget = 256 * (len(names) + 1) * buffers
                plan = board.prepare(source, spec(budget, inputs=names))
                code, size, blocks, versions = board.bundle(plan)
                self.assertEqual((size, blocks, versions), (SIZE, 2, list(range(buffers))))
                for macro, value in (("INPUT_COUNT", len(names)), ("VARIANTS", buffers),
                                     ("ELEMENTS", SIZE), ("BLOCKS", 2)):
                    self.assertIn(f"#define {macro} {value}", code.splitlines())
                for v in versions:
                    self.assertEqual(code.count(f"generated_op_v{v}("), 1)
                    self.assertIn(f"namespace generated_detail_v{v} ", code)
                self.assertNotRegex(code, r"\b(?:generated_op|generated_detail)\b")

    def test_unsupported_contracts_fail_before_compilation(self):
        for size in (65, 2**24 + 64):
            with self.assertRaises(ValueError):
                board.bundle(board.prepare(SOURCE, spec(size=size)))
        for batches, seed in ((19, 0), (129, 0), (20, -1), (20, 2**32)):
            with self.assertRaises(ValueError):
                board.groups_for([0, 1], batches, seed)

    def test_oracle_and_output_validation(self):
        graph = board.prepare(SOURCE, spec())["graph"]
        (x, y), expected = board.oracle(graph, SIZE, 123)
        self.assertEqual(expected.dtype, np.float32)
        np.testing.assert_array_equal(expected, x * x + x * y)
        np.testing.assert_array_equal(expected, board.oracle(graph, SIZE, 123)[1])
        self.assertFalse(np.array_equal(x[4:], y[4:]))
        self.assertFalse(np.array_equal(expected, board.oracle(graph, SIZE, 124)[1]))
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "y.bin"
            actual = expected.copy()
            actual[0] += board.ATOL / 2
            actual.tofile(file)
            self.assertTrue(board.verify_output(file, expected)["passed"])
            actual[[1, -1]] = [np.nan, 99]
            actual.tofile(file)
            check = board.verify_output(file, expected)
            self.assertFalse(check["passed"])
            self.assertEqual((check["checked"], check["mismatches"], check["max_abs"]), (SIZE, 2, None))
            actual[:-1].tofile(file)
            with self.assertRaises(ValueError):
                board.verify_output(file, expected)

    def test_rejects_trailing_partial_float(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "y.bin"
            expected = np.zeros(SIZE, np.float32)
            file.write_bytes(expected.tobytes() + b"\x00")
            with self.assertRaises(ValueError):
                board.verify_output(file, expected)

    def test_decision_single_candidate_and_drifting_pairs(self):
        meta = dict(device="fixture", soc="Ascend950DT", frequency="fixed", aiv=2)
        for versions, budget in (([0], 768), ([0, 1], 3072)):
            plan = board.prepare(SOURCE, spec(budget))
            frozen = board.freeze(plan, meta, "build", "inputs", 123, 20)
            groups = board.groups_for(versions, 20, 123)
            baseline = [100 if i < 30 else 110 for i in range(len(groups))]
            samples = [base if v == 0 else 80 for base, group in zip(baseline, groups) for v in group]
            case, report = board.decision(frozen, groups, samples)
            result, = report["cases"]
            self.assertEqual(case["timing"]["ordered_baselines_us"], baseline)
            self.assertEqual(result["timing_us"]["n"], 20)
            self.assertFalse(result["eligible_near_bound"])
            if len(versions) == 1:
                self.assertEqual(result["trials"], [])
                self.assertEqual(result["search_action"], "CONTINUE")
            else:
                self.assertEqual(groups.count([0, 1]), 10)
                self.assertEqual(groups.count([1, 0]), 10)
                self.assertEqual(result["ordered_drift"]["status"], "DRIFT")
                self.assertEqual(result["search_action"], "REMEASURE")
            with self.assertRaises(ValueError):
                board.decision(frozen, groups, samples[:-1])


class CollectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(source=root / "golden.py", spec=root / "spec.json", seed=123,
                                    device="fixture", frequency="fixed", batches=20, out=root / "run")
        self.args.source.write_text(SOURCE, encoding="utf-8")
        self.args.spec.write_text(json.dumps(spec()), encoding="utf-8")
        self.fault = None
        for mock in (patch.object(board.shutil, "which", side_effect=lambda name: name),
                     patch.object(board.subprocess, "run", side_effect=self.emulate)):
            mock.start()
            self.addCleanup(mock.stop)

    def emulate(self, command, cwd, **kwargs):
        if command[0] == "bisheng":
            self.assertEqual(Path(command[1]).name, "pointwise.asc")
            self.assertIn("#define VARIANTS 2", (cwd / "candidates.h").read_text())
            (cwd / "point").write_bytes(b"test binary")
            return SimpleNamespace(returncode=0, stdout="")
        count, *lines = (cwd / "jobs.txt").read_text().splitlines()
        jobs = [tuple(map(int, row.split())) for row in lines]
        self.assertEqual(int(count), len(jobs))
        log = ["DEVICE 3510 2 Ascend950DT"]
        if command[0] == "msopprof":
            (v, repeats, warmup), = jobs
            self.assertEqual((repeats, warmup), (0, 0))
            self.assertEqual(command[command.index("--launch-count") + 1], "1")
            self.assertEqual(command[-1], "./point")
            folder = cwd / command[command.index("--output") + 1] / "launch"
            folder.mkdir(parents=True)
            name = f"generated_op_v{1 - v if self.fault == 'kernel' else v}"
            if self.fault == "v10" and v == 1:
                name = "generated_op_v10"
            tables = {
                "OpBasicInfo": f"Op Name,Block Dim,Task Duration(us)\n{name},2,999\n",
                "PipeUtilization": "block_id,aiv_mte2_time(us)\n0,3\n1,4\n",
                "L2Cache": "block_id,aiv_read_hit_rate(%)\n0,8\n1,9\n",
                "Memory": ("block_id,GM_to_UB_datas(KB)\n0,0\n1,0\n" if self.fault == "counters"
                           else "block_id,GM_to_UB_datas(KB)\n0,3.5\n1,3\n"),
            }
            for key, text in tables.items():
                (folder / f"{key}.csv").write_text(text, encoding="utf-8")
        else:
            self.assertEqual(command, ["./point"])
            if jobs[0][1]:
                frozen = read_case(self.args.out / "frozen.json")
                self.assertEqual(jobs, [(v, 32, 4) for group in frozen["groups"] for v in group])
                if self.fault == "device":
                    log = ["DEVICE 3510 3 Ascend950DT"]
            else:
                self.assertEqual(jobs, [(0, 0, 0), (1, 0, 0)])
        for j, (v, n, _) in enumerate(jobs):
            if n:
                ms = [32, 20][v] * n / 1000
                log.append(f"BATCH {j} {v} {n} {ms}")
                continue
            output = cwd / f"y{v}.bin"
            self.assertFalse(output.exists())
            x, y = (np.fromfile(cwd / f"x{i}.bin", np.float32) for i in range(2))
            result = x * x + x * y
            if self.fault == "verify" and v == 1:
                result[-1] += 1
            if self.fault == "profile" and command[0] == "msopprof":
                result[0] += 1e-7  # Within tolerance, but no longer identical to the verified output.
            result.tofile(output)
        log.append(f"DONE {SIZE} 2 {count}")
        return SimpleNamespace(returncode=0, stdout="\n".join(log))

    def test_collect_binds_each_profile_but_times_holdout_only(self):
        report = board.collect(self.args)
        out = self.args.out
        self.assertEqual(report, read_case(out / "judge.json"))
        result, = report["cases"]
        trial, = result["trials"]
        self.assertEqual(result["timing_us"]["median"], 32)
        self.assertEqual(trial["candidate_us"]["median"], 20)
        self.assertEqual((trial["direction"], trial["decision"]), ("pipeline", "BETTER"))
        self.assertEqual(result["search_action"], "VALIDATE_CANDIDATE")
        self.assertFalse(result["eligible_near_bound"])
        checks = read_case(out / "verification.json")
        self.assertEqual(checks["context_id"], result["context_id"])
        self.assertEqual([c["checked"] for c in checks["checks"] if c["passed"]], [SIZE, SIZE])
        for v in (0, 1):
            folder = out / f"profile-v{v}"
            plan = board.prepare(SOURCE, spec(), profile=folder, binding=folder / "binding.json")
            self.assertTrue(plan["profile_linked"])
            self.assertEqual(plan["profile"]["metrics"]["task_duration_us"], 999)
            self.assertEqual(plan["profile"]["binding"]["build"], trial["build"] if v else result["context"]["build"])
        with self.assertRaises(FileExistsError):
            board.collect(self.args)

    def test_collect_rejects_mismatched_evidence(self):
        for fault in ("verify", "profile", "kernel", "device"):
            self.fault = fault
            self.args.out = self.args.out.parent / fault
            with self.subTest(fault=fault):
                with self.assertRaises(ValueError):
                    board.collect(self.args)
                self.assertFalse((self.args.out / "judge.json").exists())
                self.assertEqual((self.args.out / "holdout.log").exists(), fault == "device")

    def test_collect_rejects_v10_as_v1(self):
        self.fault = "v10"
        with self.assertRaises(ValueError):
            board.collect(self.args)
        self.assertTrue((self.args.out / "profile-v0" / "binding.json").exists())
        self.assertFalse((self.args.out / "profile-v1" / "binding.json").exists())
        self.assertFalse((self.args.out / "holdout.log").exists())

    def test_missing_traffic_cannot_steer_plan_or_replace_event_times(self):
        self.fault = "counters"
        with self.assertWarnsRegex(RuntimeWarning, "GM 到 UB"):
            result = board.collect(self.args)
        self.assertEqual(result["cases"][0]["timing_us"]["median"], 32)
        folder = self.args.out / "profile-v0"
        plan = board.prepare(SOURCE, spec(), profile=folder, binding=folder / "binding.json")
        self.assertFalse(plan["profile_linked"])
        self.assertIsNone(plan["profile"]["experiment"])
        self.assertIn("GM 到 UB", plan["profile"]["warnings"][-1])
        self.assertEqual(plan["next"]["basis"], "model")

    def test_offline_replay_recomputes_and_rejects_inconsistent_artifacts(self):
        report = board.collect(self.args)
        root = self.args.out
        with patch.object(board, "checked_command", side_effect=AssertionError("不可接触设备")):
            def replay():
                return board.replay(self.args.source, self.args.spec, root)

            self.assertEqual(replay(), report)
            changes = {
                "verify.log": ("DEVICE 3510 2", "DEVICE 3510 3"),
                "verification.json": ('"passed": true', '"passed": false'),
                "profile-v1/Memory.csv": ("3.5", "4.5"),
                "profile-v1/diagnosis.json": ("999", "998"),
                "profile-v0.log": ("DONE", "MISSING"),
                "holdout.log": ("BATCH 0", "BATCH 1"),
                "frozen.json": ('"seed": 123', '"seed": 456'),
                "judge.json": ("VALIDATE_CANDIDATE", "STOP_SEARCH"),
                "case.json": ("32.0", "38.0"),
            }
            for name, (before, after) in changes.items():
                with self.subTest(name=name):
                    path = root / name
                    original = path.read_bytes()
                    self.addCleanup(path.write_bytes, original)
                    self.assertIn(before.encode(), original)
                    path.write_bytes(original.replace(before.encode(), after.encode(), 1))
                    with self.assertRaises(ValueError):
                        replay()
                    path.write_bytes(original)
            self.args.source.write_text(SOURCE.replace("square()", "square() * x"), encoding="utf-8")
            with self.assertRaises(ValueError):
                replay()


class CheckedCommandTests(unittest.TestCase):
    ERROR = "aclrtSetDevice(0) failed, ACL code 507033\n"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        runner = patch.object(board.subprocess, "run")
        delay = patch("ascend950_agent.rmsnorm.board.time.sleep")
        self.run_command, self.sleep = runner.start(), delay.start()
        self.addCleanup(runner.stop)
        self.addCleanup(delay.stop)

    def test_retry_initialization_then_success(self):
        self.run_command.side_effect = [SimpleNamespace(returncode=1, stdout=self.ERROR),
                                        SimpleNamespace(returncode=0, stdout="DONE 832 2 1\n")]
        text = board.checked_command(self.root, self.root, ["./point"], "verify")
        self.assertEqual(text, "DONE 832 2 1\n")
        self.assertEqual(self.run_command.call_count, 2)
        self.sleep.assert_called_once()
        self.assertEqual((self.root / "verify.init-1.log").read_text(), self.ERROR)
        self.assertEqual((self.root / "verify.log").read_text(), text)

    def test_retry_limit_preserves_last_failure(self):
        self.run_command.return_value = SimpleNamespace(returncode=1, stdout=self.ERROR)
        with self.assertRaisesRegex(ValueError, "507033"):
            board.checked_command(self.root, self.root, ["./point"], "verify")
        self.assertEqual(self.run_command.call_count, 3)
        self.assertEqual(self.sleep.call_count, 2)
        for name in ("verify.init-1.log", "verify.init-2.log", "verify.log"):
            self.assertEqual((self.root / name).read_text(), self.ERROR)

    def test_no_retry_for_partial_timing_profiling_or_other_errors(self):
        for command, code, message in (
            (["./point"], 1, "BATCH 0 0 32 1.024\n" + self.ERROR),
            (["msopprof", "./point"], 1, self.ERROR),
            (["./point"], 1, self.ERROR.replace("507033", "507034")),
            (["./point"], 2, self.ERROR),
        ):
            with self.subTest(command=command, code=code, message=message):
                self.run_command.reset_mock()
                self.run_command.return_value = SimpleNamespace(returncode=code, stdout=message)
                with self.assertRaises(ValueError):
                    board.checked_command(self.root, self.root, command, "fixture")
                self.run_command.assert_called_once()
                self.sleep.assert_not_called()
                self.assertEqual((self.root / "fixture.log").read_text(), message)
