"""Synthetic TileLang scheduling and confirmation tests. No NPU or JIT."""

import unittest
from collections import Counter
from pathlib import Path

from ascend950_agent.evaluator import context_id
from ascend950_agent.tl import plan, policy


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "offline"


def example(name):
    return plan.load(EXAMPLES / f"{name}.py", EXAMPLES / f"{name}.json")


def record(order, costs):
    return dict(groups=order, rows=[[v, costs[v]] for group in order for v in group])


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.design = example("fused")
        self.meta = dict(runtime_soc="Ascend950DT_9574", arch=3510, aiv=56, backend="pto")
        self.settings = dict(device="test", frequency="test", seed=950, batches=32,
                             rounds=2, order=list(range(8)))
        self.checks = {str(i): dict(status="pass", build=f"test-v{i}",
                                    checks=[dict(dataset=dict(seed=950, inputs="fixture", reference="ref"))])
                       for i in range(8)}
        self.calls = {}

    def confirm(self, costs=None):
        def read(label, order, frozen=None):
            self.assertNotIn(label, self.calls)
            self.calls[label] = (order, frozen)
            return record(order, (costs or {}).get(label, [100] * 8))

        return policy.confirmation(self.design, self.settings, self.meta, self.checks, read)

    def test_direction_requires_one_change(self):
        variants = self.design["variants"]
        self.assertEqual([policy.direction(variants[0], v) for v in variants],
                         ["control", "pipeline", "algorithm", "control",
                          "tiling", "control", "control", "control"])
        rms = example("rmsnorm")["variants"]
        self.assertEqual(policy.direction(rms[0], rms[4]), "tiling")
        self.assertEqual(policy.direction(rms[0], rms[6]), "control")

    def test_queue_disregards_unreliable_profile(self):
        variants = self.design["variants"]
        hint = dict(experiment=dict(direction="tiling"))
        self.assertEqual(policy.queue(variants, hint), [0, 4, 1, 2, 3, 5, 6, 7])
        self.assertEqual(policy.queue(variants, dict(experiment=dict(direction="algorithm"))),
                         [0, 2, 1, 4, 3, 5, 6, 7])
        self.assertEqual(policy.queue(variants, dict(hint, issue="missing counters")),
                         policy.queue(variants, {}))

    def test_balanced_groups_preserve_log_order(self):
        order = policy.groups(3, [2, 7], 32, 950, True)
        self.assertEqual(order, policy.groups(3, [2, 7], 32, 950, True))
        self.assertEqual(Counter(map(tuple, order)),
                         {(3,): 32, (3, 2): 16, (2, 3): 16, (3, 7): 16, (7, 3): 16})
        rows = [[i, 10 + j if i == 3 else i] for j, group in enumerate(order) for i in group]
        alone, pairs, ordered = policy.measured(dict(groups=order, rows=rows), 3, order)
        self.assertEqual(ordered, list(range(10, 106)))
        self.assertEqual(alone, [10 + j for j, g in enumerate(order) if g == [3]])
        for v in (2, 7):
            self.assertEqual(pairs[v], [[10 + j, v] for j, g in enumerate(order) if v in g])

    def test_mismatched_or_invalid_measurements_rejected(self):
        order = [[0], [1, 0]]
        good = record(order, [3, 2])
        for invalid in (dict(good, groups=order[::-1]), dict(good, rows=good["rows"][:-1]),
                        dict(good, rows=[[0, 3], [0, 3], [1, 2]]),
                        record(order, [0, 2]), record(order, [3, float("nan")])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                policy.measured(invalid, 0, order)

    def test_all_directions_exhausted_without_physical_bound(self):
        result = self.confirm()
        self.assertEqual(len(result["screen"]), 7)
        self.assertEqual(len(result["rounds"]), 1)
        self.assertEqual(result["judge"]["search_action"], "STOP_SEARCH")
        self.assertEqual(result["judge"]["bound_status"], "NO_BOUND")
        self.assertFalse(result["judge"]["eligible_near_bound"])
        self.assertIsNone(result["judge"]["remaining_reduction_upper"])
        self.assertAlmostEqual(result["interval_alpha"], 0.05 / (2 * (1 + 3 * 7)))
        order, frozen = self.calls["confirm-0"]
        self.assertEqual(frozen["context"]["order_sha256"], plan.signature(order))
        self.assertEqual(context_id(frozen), result["judge"]["context_id"])
        self.assertEqual(len(result["case"]["timing"]["ordered_baselines_us"]), 8 * 32)

    def test_multiple_better_candidates_promote_fastest_and_reconfirm(self):
        # Screening misses v7. Fresh pairs identify the composite control as fastest.
        self.settings["order"] = [0, 4, 1, 2, 7, 3, 5, 6]
        costs = [100, 90, 100, 100, 100, 100, 100, 65]
        r = self.confirm({"confirm-0": costs, "confirm-1": costs})
        self.assertEqual([(item["version"], item["action"]) for item in r["rounds"]],
                         [(0, "VALIDATE_CANDIDATE"), (7, "STOP_SEARCH")])
        self.assertEqual(r["version"], 7)
        self.assertEqual(r["case"]["context"]["build"], "test-v7")
        self.assertEqual(r["judge"]["timing_us"]["median"], 65)
        self.assertTrue(r["complete"])
        self.assertEqual(len(r["judge"]["trials"]), 7)
        self.assertEqual([g for g in self.calls["confirm-1"][0] if len(g) == 1], [[7]] * 32)

    def test_unconfirmed_promotion_is_not_complete(self):
        self.settings["rounds"] = 1
        result = self.confirm({"confirm-0": [100, 80] + [100] * 6})
        self.assertEqual(result["judge"]["search_action"], "VALIDATE_CANDIDATE")
        self.assertEqual(result["version"], 0)
        self.assertFalse(result["complete"])

    def test_exact_gain_threshold_remeasures_with_new_groups(self):
        borderline = [100, 98] + [100] * 6
        r = self.confirm({"screen-v1": borderline, "confirm-0": borderline})
        self.assertEqual([(item["version"], item["batches"], item["action"]) for item in r["rounds"]],
                         [(0, 32, "REMEASURE"), (0, 64, "STOP_SEARCH")])
        self.assertEqual(r["judge"]["timing_us"]["n"], 64)
        self.assertEqual(r["judge"]["records"]["timing"], "confirm-1.json")
        self.assertNotEqual(context_id(self.calls["confirm-0"][1]), context_id(self.calls["confirm-1"][1]))

    def test_batch_cap_does_not_certify_unresolved_comparison(self):
        self.settings["batches"] = 128
        r = self.confirm({"confirm-0": [100, 98] + [100] * 6})
        self.assertEqual(r["judge"]["search_action"], "REMEASURE")
        self.assertEqual(len(r["rounds"]), 1)
        self.assertFalse(r["complete"])

    def test_drift_overrules_apparent_gain(self):
        def read(label, order, frozen=None):
            if frozen is None:
                return record(order, [100] * 8)
            rows = [[v, (100 if j < len(order) // 2 else 115) * (0.8 if v == 1 else 1)]
                    for j, group in enumerate(order) for v in group]
            return dict(groups=order, rows=rows)

        r = policy.confirmation(self.design, self.settings, self.meta, self.checks, read)
        self.assertEqual([item["action"] for item in r["rounds"]], ["REMEASURE", "REMEASURE"])
        self.assertEqual(r["judge"]["ordered_drift"]["status"], "DRIFT")
        self.assertEqual(r["version"], 0)
        self.assertFalse(r["complete"])

    def test_failed_precision_excludes_candidate_and_blocks_stop(self):
        self.checks["3"] = dict(status="fail")
        result = self.confirm()
        self.assertNotIn(3, result["valid"])
        self.assertFalse(any(3 in g for order, _ in self.calls.values() for g in order))
        self.assertEqual(result["judge"]["search_action"], "CONTINUE")
        self.assertTrue(result["judge"]["pending"])
        self.assertEqual(len(result["judge"]["trials"]), 6)

    def test_failed_baseline_cancels_all_timing(self):
        self.checks["0"] = dict(status="fail")
        with self.assertRaises(ValueError):
            self.confirm()
        self.assertFalse(self.calls)

    def test_only_baseline_left(self):
        for i in range(1, 8):
            self.checks[str(i)] = dict(status="fail")
        result = self.confirm()
        self.assertEqual(result["screen"], [])
        self.assertEqual(self.calls["confirm-0"][0], [[0]] * 32)
        self.assertEqual(result["judge"]["trials"], [])
        self.assertEqual(result["judge"]["search_action"], "CONTINUE")

    def test_rms_winner_weight_passes_match_logical_blocks(self):
        self.design = example("rmsnorm")
        self.design["variants"] = self.design["variants"][:8]  # SIMT-only fallback
        faster = [100] * 4 + [50] + [100] * 3
        result = self.confirm({label: faster for label in
                               ("screen-v4", "screen-v5", "screen-v6", "screen-v7", "confirm-0")})
        self.assertEqual(result["version"], 4)
        self.assertEqual(result["case"]["tensors"][1]["passes"], 256)
        self.assertNotIn("passes", self.design["tensors"][1])
        self.assertEqual(result["judge"]["search_action"], "REPLAN")
        self.assertFalse(result["judge"]["eligible_near_bound"])
        self.assertFalse(result["complete"])

    def test_full_simd_and_simt_grid(self):
        self.design = example("rmsnorm")
        self.settings["order"] = list(range(16))
        for i in range(8, 16):
            self.checks[str(i)] = dict(self.checks["0"], build=f"test-v{i}")
        costs = [100] * 15 + [50]
        result = self.confirm({**{f"screen-v{i}": costs for i in range(1, 16)}, "confirm-0": costs})
        self.assertEqual(result["version"], 15)
        self.assertTrue(result["complete"])
        self.assertEqual(result["case"]["context"]["mode"], "SIMD")
