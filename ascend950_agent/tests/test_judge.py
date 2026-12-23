"""Integration checks including the archived 950DT profiles in this repository."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

from ascend950_agent.evaluator import context_id, evaluate
from ascend950_agent.judge import read_case, run


ROOT = Path(__file__).resolve().parents[1]
ADD = ROOT / "examples" / "add_demo.json"
RMS = ROOT / "examples" / "rmsnorm_demo.json"
PROFILES = ROOT.parent / "1216didi_tilelang_training" / "assets" / "data"


def board_fixture():
    # Test the record-binding logic only. These identifiers are local unit-test fixtures.
    c = read_case(ADD)
    c.update(id="fixture", origin="board")
    c["context"].update(device="fixture-device", build="fixture-v1")
    c["resources"][0]["reviewer"] = "fixture-reviewer"
    for item in (c["verification"], c["timing"], *c["resources"]):
        item["context_id"] = context_id(c)
    return c


class JudgeTests(unittest.TestCase):
    def test_demo_cannot_pass_by_relabeling(self):
        c = read_case(ADD)
        c["origin"] = "board"
        result = evaluate(c)
        self.assertFalse(result["eligible_near_bound"])
        self.assertEqual(result["search_action"], "COLLECT_EVIDENCE")

    def test_context_mismatch_or_wrong_record_prevents_acceptance(self):
        c = board_fixture()
        self.assertTrue(evaluate(c)["eligible_near_bound"])
        for field, value in [("aiv", 56), ("build", "new"), ("dtype", "fp16"),
                             ("frequency", "boost"), ("soc", "Ascend950DT")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                changed = board_fixture()
                changed["context"][field] = value
                evaluate(changed)
        c["verification"]["build"] = "unrelated"
        with self.assertRaises(ValueError):
            evaluate(c)

    def test_missing_binding_or_unknown_cache_prevents_acceptance(self):
        c = board_fixture()
        del c["resources"][0]["context_id"]
        self.assertFalse(evaluate(c)["eligible_near_bound"])
        c = read_case(ADD)
        c["context"]["cache"] = "unknown"
        c["resources"] = []
        self.assertEqual(evaluate(c)["bound_status"], "INSUFFICIENT_EVIDENCE")

    def test_near_bound_does_not_hide_pending_work(self):
        c = board_fixture()
        c["search"] = {"pending": ["one more layout"]}
        result = evaluate(c)
        self.assertEqual(result["bound_status"], "NEAR_BOUND")
        self.assertEqual(result["search_action"], "CONTINUE")

    def test_family_correction_and_failed_critical_case(self):
        a, b = board_fixture(), board_fixture()
        b["id"] = "another-shape"
        b["context"]["shape"] = "64x4096"
        b["resources"] = []
        b["verification"].update(passed=False, context_id=context_id(b))
        b["timing"]["context_id"] = context_id(b)
        self.assertTrue(run([a], [])["all_listed_cases_near_bound"])
        report = run([a, b], [])
        self.assertFalse(report["all_listed_cases_near_bound"])
        self.assertEqual(report["policy"]["interval_alpha"], 0.025)
        with self.assertRaises(ValueError):
            run([a, a], [])

    def test_vector_timing_cannot_confer_bound(self):
        c = read_case(RMS)
        result = run([c], [])["cases"][0]
        self.assertEqual(result["bound_status"], "NO_BOUND")
        self.assertEqual(result["reference_status"], "NEAR_REFERENCE")
        self.assertEqual(result["search_action"], "STOP_SEARCH")
        self.assertEqual(result["dominant"]["plan"]["us"], 14208 / 1650)
        c["vf"][0]["max_core_elements"] = 10
        with self.assertRaises(ValueError):
            evaluate(c)

    def test_reject_unmodeled_vector_instruction_or_simt(self):
        for path in ("SIMT", "SIMD"):
            c = read_case(RMS)
            c["context"]["mode"] = path
            if path == "SIMD":
                c["vf"][0]["dtype"] = "fp8"
            with self.assertRaises(ValueError):
                evaluate(c)

    def test_baseline_drift_forces_remeasurement(self):
        c = read_case(RMS)
        c["timing"]["samples_us"] = [110] * 20
        result = evaluate(c)
        self.assertTrue(result["baseline_drift"])
        self.assertEqual(result["search_action"], "REMEASURE")

    def test_cli(self):
        command = [sys.executable, "-X", "utf8", "-B", str(ROOT / "judge.py"), str(ADD)]
        data = subprocess.check_output([*command, "--json"], encoding="utf-8")
        case = json.loads(data)["cases"][0]
        key = subprocess.check_output([*command, "--context-id"], encoding="utf-8")
        self.assertEqual(key.strip(), case["context_id"])
        failed = subprocess.run([*command, "--gap", "nan"], capture_output=True)
        self.assertEqual(failed.returncode, 2)

    @unittest.skipUnless(PROFILES.exists(), "缺少仓库配套采集")
    def test_real_profiles_only_have_diagnostic_weight(self):
        paths = sorted(PROFILES.glob("prompt_logprobs_*_trace/OPPROF_*"))
        report = run([], paths)
        self.assertFalse(report["all_listed_cases_near_bound"])
        cases = report["profiles_diagnostic_only"]
        self.assertEqual([round(p["basic"]["task_duration_us"], 3) for p in cases],
                         [40.08, 81.684, 52.267])
        for p in cases:
            self.assertFalse(p["eligible_near_bound"])
            self.assertEqual(p["pipe"]["aiv_vec_ratio"]["count"], 56)
        sinh = run([], [next(PROFILES.glob("sinh_simd_4096/OPPROF_*"))])
        self.assertEqual(sinh["profiles_diagnostic_only"][0]["pipe"]["aiv_time(us)"]["count"], 512)
