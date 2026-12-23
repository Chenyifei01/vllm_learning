"""Offline protocol, provenance and model checks. No device evidence is produced."""

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from ascend950_agent.calibrate import check_loops, decode, demo, encode, read_device
from ascend950_agent.calibration import Job, compare, plan, summarize, with_reference
from ascend950_agent.evaluator import evaluate
from ascend950_agent.judge import read_case


ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "ascend950_agent/examples/transfer_demo.json"


class PlanningTests(unittest.TestCase):
    def test_asm_requires_distinct_accumulators(self):
        lines = ["VLOOPV2_V310 S3, #8, #1, #1"]
        lines += [f"VADD.f32 V{i}, V{i}, V8, P1" for i in range(8)]
        lines += ["VLOOPV2_V310 S3, #1, #1, #1", "VADD.f32 V0, V0, V1, P1"]
        assembly = "\n".join(lines)
        self.assertEqual(check_loops(assembly), [1, 8])
        self.assertEqual(check_loops(assembly.replace("V4, V4", "V3, V3")), [1])
        self.assertEqual(check_loops(assembly.replace("V4, V4", "V4, V1")), [1])

    def test_protocol_round_trip(self):
        protocol = demo()["protocol"]
        job = Job(3, 65536, 56, 2)
        self.assertEqual(encode([job], protocol), "1 20 32 4\n3 65536 56 2 0 0\n")
        line = "VERIFIED 3 65536 56 2 0 0" + " 1.25" * 20
        point, = decode("DEVICE 3510 56 Ascend950DT\n" + line, [job], protocol)
        self.assertEqual(point["batch_ms"], [1.25] * 20)
        self.assertEqual(point["job"], asdict(job))
        for invalid in ("", line + "\n" + line, line.replace("56 2", "28 2"), line[:-5]):
            with self.assertRaises(ValueError):
                decode(invalid, [job], protocol)

    def test_job_bounds(self):
        protocol = demo()["protocol"]
        jobs = plan(56, protocol, [65536, 4194304, 16777216], [1, 2])
        self.assertEqual(len(jobs), 61)
        self.assertEqual(max(j.allocation for j in jobs), 512 * 1024**2)
        for bad in (Job(2, 63, 1), Job(1, 65536, 57), Job(3, 2**26, 1, 2),
                    Job(3, 128, 1, 3), Job(4, 512, 1, 1, 65536, 1), Job(1, 128, 3)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bad.check(56, 32)

    def test_runtime_identity(self):
        args = SimpleNamespace(soc="Ascend950DT", frequency="test", device="fixture")
        line = "DEVICE 3510 56 Ascend950DT_Example"
        self.assertEqual(read_device(line, args)["aiv"], 56)
        for invalid in ("", line.replace("DT", "PR"), line.replace("3510", "2201"),
                        line.replace("56", "0"), line + "\n" + line):
            with self.assertRaises(ValueError):
                read_device(invalid, args)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.db = demo()
        self.case = read_case(CASE)

    def attach(self):
        return with_reference(self.case, self.db, "simulation")

    def test_units_and_traffic(self):
        for point in self.db["points"]:
            point["batch_ms"] = [1.024] * 20
        report = summarize(self.db)
        for row in report["points"]:
            self.assertEqual(row["us"]["median"], 32.0)
            job = row["job"]
            if job["pattern"] != 4:
                expected = (job["pattern"] + 1) * 4 * job["elements"]
                self.assertEqual(row["logical_bytes"], expected)
                self.assertAlmostEqual(row["logical_gb_s"], expected / 32000)
        self.assertEqual([fit["status"] for fit in report["vf"]], ["UNRESOLVED"] * 2)

    def test_vf_cost_and_nonlinearity(self):
        a, b = summarize(self.db)["vf"]
        self.assertAlmostEqual(a["ns_per_vector_add"], 4)
        self.assertAlmostEqual(b["ns_per_vector_add"], 1)
        self.assertAlmostEqual(b["elements_per_us"], 64000)
        self.db["points"][-3]["batch_ms"] = [500] * 20
        self.assertEqual(summarize(self.db)["vf"][1]["status"], "NONLINEAR")

    def test_bad_evidence(self):
        for key, bad in (("verified", False), ("batch_ms", [1] * 19),
                         ("batch_ms", [float("nan")] * 20), ("batch_ms", [-1] * 20)):
            db = demo()
            db["points"][0][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(db)
        self.db["points"].append(self.db["points"][0])
        with self.assertRaises(ValueError):
            summarize(self.db)

    def test_transfer_never_certifies_or_mutates(self):
        result = evaluate(self.attach())
        self.assertNotIn("resources", self.case)
        self.assertEqual(result["reference_status"], "NEAR_REFERENCE")
        self.assertEqual(result["bound_status"], "NO_BOUND")
        self.assertEqual(result["search_action"], "CONTINUE")
        self.assertFalse(result["eligible_near_bound"])
        self.assertEqual(result["dominant"]["reference"]["resource"], "add/4194304/56/1")
        self.case["context"].update(cache="rotating", slots=2)
        result = evaluate(self.attach())
        self.assertEqual(result["reference_status"], "REFERENCE_BEATEN")
        self.assertEqual(result["dominant"]["reference"]["resource"], "add/4194304/56/2")

    def test_reject_mismatch(self):
        for key, val in (("device", "different"), ("soc", "Ascend950PR"), ("aiv", 72),
                         ("frequency", "other"), ("scope", "kernel"), ("repeats", 1),
                         ("dtype", "bf16"), ("layout", "NZ"), ("mode", "SIMT"),
                         ("contiguous", False), ("cache", "cold"), ("blocks", 2), ("slots", 2),
                         ("shape", "1x64")):
            self.case = read_case(CASE)
            self.case["context"][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.attach()
        self.case = read_case(CASE)
        self.case["origin"] = "board"
        with self.assertRaises(ValueError):
            self.attach()
        self.db["origin"] = "board"
        with self.assertRaises(ValueError):
            self.attach()

    def board_fixture(self, stamp):
        # In-memory unit-test schema only. Never write this as device evidence.
        db = demo()
        db.update(origin="board", collected_utc=stamp, source_sha256="0"*64, binary_sha256="1"*64)
        db["hardware"]["device"] = "test-fixture"
        return db

    def test_reproducibility_and_drift(self):
        a, b = self.board_fixture("test1"), self.board_fixture("test2")
        self.case["origin"] = "board"
        self.case["context"]["device"] = "test-fixture"
        with self.assertRaises(ValueError):
            with_reference(self.case, a, "test")
        result = with_reference(self.case, a, "test", [b])
        self.assertEqual(result["resources"][0]["calibration_runs"], 2)
        self.assertFalse(evaluate(result)["eligible_near_bound"])
        self.assertEqual(summarize(a)["vf"][0]["status"], "CHECK_ASSEMBLY")
        target = next(p for p in b["points"] if p["job"] == asdict(Job(2, 4194304, 56)))
        target["batch_ms"] = [v * 1.2 for v in target["batch_ms"]]
        stats = compare([a, b])
        self.assertEqual(stats["usable"], len(stats["points"]) - 1)
        with self.assertRaisesRegex(ValueError, "DRIFT"):
            with_reference(self.case, a, "test", [b])
        target["batch_ms"] = [1]*10 + [2]*10
        with self.assertRaisesRegex(ValueError, "NOISY"):
            with_reference(self.case, a, "test", [b])
        b["points"].remove(target)
        with self.assertRaisesRegex(ValueError, "INSUFFICIENT"):
            with_reference(self.case, a, "test", [b])

    def test_cross_run_identity(self):
        a, b = self.board_fixture("test1"), self.board_fixture("test2")
        with self.assertRaises(ValueError):
            compare([a, a])
        b["binary_sha256"] = "b"*64
        with self.assertRaises(ValueError):
            compare([a, b])

    def test_reject_noise_and_bad_geometry(self):
        point = next(p for p in self.db["points"] if p["job"] == asdict(Job(2, 4194304, 56)))
        point["batch_ms"] = [1] * 10 + [2] * 10
        with self.assertRaises(ValueError):
            self.attach()
        self.db = demo()
        self.case["tensors"][0]["shape"] = [1]
        with self.assertRaises(ValueError):
            self.attach()

    def test_cli_replay_and_duplicate_output(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = str(Path(folder) / "demo.json")
            cmd = [sys.executable, "-X", "utf8", "-B", "-m", "ascend950_agent.calibrate"]
            write = [*cmd, "demo", "--out", raw, "--json"]
            first = subprocess.check_output(write, cwd=ROOT)
            second = subprocess.check_output([*cmd, "report", raw, "--json"], cwd=ROOT)
            self.assertEqual(first, second)
            self.assertNotEqual(subprocess.run(write, cwd=ROOT, capture_output=True).returncode, 0)
            output = subprocess.check_output(
                [sys.executable, "-X", "utf8", "-B", "ascend950_agent/judge.py", str(CASE),
                 "--calibration", raw, "--json"], cwd=ROOT)
            self.assertFalse(json.loads(output)["all_listed_cases_near_bound"])
