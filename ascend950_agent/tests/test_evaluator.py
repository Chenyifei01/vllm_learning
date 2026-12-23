"""Synthetic test cases only. No measurements or hardware limits are asserted."""

import json
import unittest
from pathlib import Path

from ascend950_agent.evaluator import evaluate, median_interval


DEMO = Path(__file__).resolve().parents[1] / "examples" / "add_demo.json"


def example():
    return json.loads(DEMO.read_text(encoding="utf-8"))


class TestMedianInterval(unittest.TestCase):
    def test_order_statistics(self):
        stats = median_interval(list(range(20, 0, -1)))
        self.assertEqual(stats["median"], 10.5)
        self.assertEqual(stats["interval"], [6, 15])
        # Sum of C(20, j) for j = 0..5 on each side.
        self.assertAlmostEqual(stats["coverage"], 1 - 2 * 21700 / 2**20)

    def test_insufficient_samples(self):
        self.assertIsNone(median_interval([])["median"])
        self.assertIsNone(median_interval([1] * 11)["interval"])
        self.assertEqual(median_interval([1] * 12)["interval"], [1, 1])

    def test_reject_non_finite_or_boolean(self):
        for value in (float("inf"), float("nan"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                median_interval([1, value])


class TestEvidence(unittest.TestCase):
    def setUp(self):
        self.case = example()
        self.case["timing"]["samples_us"] = [100] * 20
        self.bound, self.ref, self.plan = self.case["resources"]
        self.bound.update(work=95, per_us=1)

    def test_demo_never_certifies_a_real_device(self):
        result = evaluate(example())
        self.assertEqual(result["bound_status"], "NEAR_BOUND")
        self.assertFalse(result["eligible_near_bound"])

    def test_use_largest_lower_bound_without_adding_or_counting_plan(self):
        self.case["resources"].append(dict(self.bound, resource="other", work=70))
        self.plan.update(work=105, per_us=1)
        result = evaluate(self.case)
        self.assertEqual(result["dominant"]["bound"]["us"], 95)
        self.assertEqual(result["dominant"]["plan"]["us"], 105)
        self.assertEqual(result["bound_status"], "NEAR_BOUND")
        self.assertAlmostEqual(result["remaining_reduction_upper"], 0.05)
        self.assertEqual(result["search_action"], "STOP_NEAR_BOUND")

    def test_use_upper_interval_endpoint_not_median(self):
        self.case["timing"]["samples_us"] = [100] * 14 + [110] * 6
        result = evaluate(self.case)
        self.assertEqual(result["bound_status"], "GAP_UNRESOLVED")
        self.assertAlmostEqual(result["remaining_reduction_upper"], 1 - 95 / 110)

    def test_overlapping_or_inconsistent_bound_yields_no_headroom_number(self):
        self.case["timing"]["samples_us"] = [90] * 10 + [100] * 10
        for bound, status, action in [(95, "BOUND_OVERLAP", "REMEASURE"),
                                      (101, "MODEL_CONFLICT", "AUDIT_MODEL")]:
            with self.subTest(bound=bound):
                self.bound["work"] = bound
                result = evaluate(self.case)
                self.assertEqual(result["bound_status"], status)
                self.assertEqual(result["search_action"], action)
                self.assertIsNone(result["remaining_reduction_upper"])

    def test_reference_is_never_a_physical_bound(self):
        self.case["resources"] = [self.ref]
        self.case["timing"]["samples_us"] = [98] * 10 + [100] * 10
        for us, status in [(85, "BELOW_REFERENCE"), (96, "NEAR_REFERENCE"),
                           (99, "OVERLAP"), (101, "REFERENCE_BEATEN")]:
            with self.subTest(us=us):
                self.ref.update(work=us, per_us=1)
                result = evaluate(self.case)
                self.assertEqual(result["reference_status"], status)
                self.assertEqual(result["bound_status"], "NO_BOUND")
                self.assertIsNone(result["remaining_reduction_upper"])
                self.assertFalse(result["eligible_near_bound"])

    def test_rereads_affect_plan_only(self):
        self.case["tensors"][0]["passes"] = 3
        self.plan.update(work="plan_bytes", unit="B")
        result = evaluate(self.case)
        size = 4096 * 4096 * 2
        self.assertEqual(result["traffic"]["logical_bytes"], 3 * size)
        self.assertEqual(result["dominant"]["reference"]["work"], 3 * size)
        self.assertEqual(result["dominant"]["plan"]["work"], 5 * size)
        self.assertTrue(result["warnings"])
        self.ref.update(work="plan_bytes")
        with self.assertRaises(ValueError):
            evaluate(self.case)

    def test_reject_unsupported_bound_or_mismatched_context(self):
        for key, value in [("work", "logical_bytes"), ("work", "plan_bytes"),
                           ("basis", "benchmark"), ("reviewer", ""), ("necessity", ""),
                           ("capacity", ""), ("scope", "end_to_end"), ("cache", "warm"),
                           ("soc", "Ascend950DT"), ("per_us", 0)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.case["resources"] = [dict(self.bound, **{key: value})]
                evaluate(self.case)

    def test_insufficient_evidence_blocks_a_favorable_result(self):
        for section, key, value in [("timing", "samples_us", [65] * 11),
                                    ("timing", "holdout", False), ("timing", "independent", False),
                                    ("verification", "record", ""), ("context", "aiv", 0),
                                    ("context", "mode", "MIX")]:
            with self.subTest(section=section, key=key):
                case = example()
                case[section][key] = value
                result = evaluate(case)
                self.assertEqual(result["bound_status"], "INSUFFICIENT_EVIDENCE")
                self.assertEqual(result["search_action"], "COLLECT_EVIDENCE")
                self.assertIsNone(result["remaining_reduction_upper"])
                self.assertTrue(result["evidence_gaps"])

    def test_failed_verification_overrides_budget_and_performance(self):
        self.case["verification"]["passed"] = False
        self.case["search"] = {"budget_exhausted": True}
        result = evaluate(self.case)
        self.assertEqual(result["bound_status"], "INVALID")
        self.assertEqual(result["search_action"], "REJECT")
        self.assertFalse(result["eligible_near_bound"])


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.case = example()
        self.case["timing"]["samples_us"] = [100] * 20
        self.case["resources"] = []
        self.search = {"paired_holdout": True, "pending": [], "trials": []}
        self.case["search"] = self.search

    def add_trial(self, direction, candidate=99):
        trial = {"direction": direction, "base": self.case["context"]["build"],
                 "build": f"candidate-{len(self.search['trials'])}", "correct": True,
                 "record": "synthetic-pairs", "pairs_us": [[100, candidate] for _ in range(20)]}
        self.search["trials"].append(trial)
        return trial

    def test_search_exhaustion_does_not_prove_optimality(self):
        for direction in ("tiling", "pipeline", "algorithm"):
            self.add_trial(direction)
        result = evaluate(self.case)
        self.assertEqual(result["bound_status"], "NO_BOUND")
        self.assertEqual(result["search_action"], "STOP_SEARCH")
        self.search["pending"] = ["new layout"]
        self.assertEqual(evaluate(self.case)["search_action"], "CONTINUE")
        self.search["budget_exhausted"] = True
        self.assertEqual(evaluate(self.case)["search_action"], "BUDGET_EXHAUSTED")

    def test_stagnation_in_one_direction_requires_replanning(self):
        for _ in range(3):
            self.add_trial("tiling")
        self.assertEqual(evaluate(self.case)["search_action"], "REPLAN")

    def test_gain_must_exceed_threshold_on_independent_pairs(self):
        trial = self.add_trial("algorithm", candidate=98)
        self.assertEqual(evaluate(self.case)["trials"][0]["decision"], "UNRESOLVED")
        trial["pairs_us"] = [[100, 96]] * 20
        self.assertEqual(evaluate(self.case)["search_action"], "VALIDATE_CANDIDATE")
        self.search["paired_holdout"] = False
        self.assertEqual(evaluate(self.case)["search_action"], "REMEASURE")

    def test_candidate_with_uncertain_gain_needs_remeasurement(self):
        trial = self.add_trial("algorithm")
        trial["pairs_us"] = [[100, 96]] * 10 + [[100, 100]] * 10
        self.assertEqual(evaluate(self.case)["search_action"], "REMEASURE")
        trial["correct"] = False
        self.assertEqual(evaluate(self.case)["search_action"], "CONTINUE")

    def test_faster_holdout_can_contradict_the_incumbent_bound(self):
        bound = example()["resources"][0]
        bound.update(work=95, per_us=1)
        self.case["resources"] = [bound]
        self.case["timing"]["samples_us"] = [100] * 20
        self.add_trial("algorithm", candidate=85)
        result = evaluate(self.case)
        self.assertEqual(result["bound_status"], "MODEL_CONFLICT")
        self.assertEqual(result["search_action"], "AUDIT_MODEL")
        self.assertIsNone(result["remaining_reduction_upper"])

    def test_correct_candidate_requires_traceable_pairs(self):
        trial = self.add_trial("pipeline")
        del trial["record"]
        with self.assertRaises(ValueError):
            evaluate(self.case)

    def test_reject_changed_base_or_duplicate_build(self):
        first = self.add_trial("pipeline")
        second = self.add_trial("tiling")
        second["base"] = "stale"
        with self.assertRaises(ValueError):
            evaluate(self.case)
        second.update(base=first["base"], build=first["build"])
        with self.assertRaises(ValueError):
            evaluate(self.case)
