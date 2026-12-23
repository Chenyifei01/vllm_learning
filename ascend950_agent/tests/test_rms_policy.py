"""Synthetic profiles and timings for the RMSNorm policy. No device evidence."""

import unittest
from collections import Counter

from ascend950_agent.evaluator import context_id, evaluate, traffic
from ascend950_agent.rmsnorm.policy import (
    DIRECTIONS, VARIANTS, decide, freeze, neighbors, plan, priority, schedule, search, signals, split,
)


def profile(vec=8, scalar=4, mte2=2, mte3=1, blocks=56):
    times = dict(vec=vec, scalar=scalar, mte2=mte2, mte3=mte3)
    return {
        "basic": {"op_name": "rms_norm", "block_dim": str(blocks)},
        "memory": {"GM_to_UB_datas(KB)": {"count": blocks, "mean": 64}},
        "pipe": {f"aiv_{k}_time(us)": {"count": blocks, "mean": t} for k, t in times.items()},
    }


def timings(groups, costs, alone=None):
    return [alone if len(g) == 1 and alone is not None else costs[v] for g in groups for v in g]


def fixture(v, rows=113):
    meta = dict(aiv=56, device="simulated", frequency="demo", soc="Ascend950DT")
    case = freeze(v, rows, meta, "demo-build", "demo-input", "demo-golden", scope="neighbors")
    case["origin"] = "demo"
    return case


class RmsPlanTests(unittest.TestCase):
    def test_frozen_traffic_matches_plan_and_tail(self):
        for rows, blocks, longest in ((1, 1, 1), (56, 56, 1), (113, 56, 3), (8192, 56, 147)):
            spec = plan(rows, 56)
            self.assertEqual((spec["blocks"], spec["max_rows_per_block"]), (blocks, longest))
            for item in spec["candidates"]:
                v = item["variant"]
                case = fixture(v, rows)
                self.assertEqual(case["context"]["blocks"], blocks)
                io = traffic(case["tensors"])
                self.assertEqual(io["logical_bytes"], spec["contract"]["logical_bytes"])
                self.assertEqual(io["plan_read"], (rows + (blocks if v else rows)) * 16384)
                self.assertEqual(io["plan_read"], item["gm_to_ub_bytes"])
                self.assertEqual(io["plan_write"], item["ub_to_gm_bytes"])
        self.assertEqual(spec["candidates"][4]["queue_bytes"], 9 * 16384)
        for rows, aiv in ((0, 1), (8193, 56), (1, 0), (1, True), (1, 1025)):
            with self.subTest(rows=rows, aiv=aiv), self.assertRaises(ValueError):
                plan(rows, aiv)

    def test_single_variable_graph(self):
        self.assertEqual(len(set(VARIANTS)), 9)
        self.assertEqual(neighbors(0), {1: "reuse"})
        for v, config in enumerate(VARIANTS):
            near = neighbors(v)
            for other, field in near.items():
                self.assertEqual(neighbors(other)[v], field)
                self.assertEqual(config._replace(**{field: getattr(VARIANTS[other], field)}), VARIANTS[other])
            if v:
                self.assertEqual({DIRECTIONS[k] for k in near.values()}, {"tiling", "pipeline", "algorithm"})

    def test_profile_coverage_and_units(self):
        p = profile()
        c = signals(p, 56)
        self.assertIsNone(c["ub_to_gm_kb"])
        self.assertEqual(c["gm_to_ub_kb"], 56 * 64)
        self.assertEqual(c["vec"], 8)
        p["memory"]["UB_to_GM_datas(KB)"] = {"count": 56, "mean": 32}
        self.assertEqual(signals(p, 56)["ub_to_gm_kb"], 56 * 32)
        for table, name, value in (
            ("basic", "op_name", "other_op"), ("basic", "block_dim", "55"),
            ("memory", "GM_to_UB_datas(KB)", {}), ("memory", "UB_to_GM_datas(KB)", {"count": 55}),
            ("pipe", "aiv_scalar_time(us)", {"count": 55}),
        ):
            bad = {k: dict(t) for k, t in p.items()}
            bad[table][name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                signals(bad, 56)

    def test_counters_drive_priority(self):
        spec = plan(113, 56)
        for field, change in (("vec", "chains"), ("scalar", "rows_per_tile"),
                              ("mte2", "buffers"), ("mte3", "buffers")):
            c = signals(profile(**{field: 100}), 56)
            first = priority(3, c, spec)[0]
            self.assertEqual(neighbors(3)[first], change)
        c = signals(profile(mte2=100), 56)
        self.assertEqual(priority(1, c, spec)[0], 0)
        c["gm_to_ub_kb"] = spec["candidates"][1]["gm_to_ub_bytes"] / 1024
        self.assertEqual(priority(1, c, spec)[-1], 0)

    def test_suspect_profile_falls_back_to_fixed_order(self):
        def inspect(v):
            data = profile(scalar=100)
            if v == 1:
                data["memory"]["GM_to_UB_datas(KB)"]["mean"] = 0
            return data

        def measure(groups, label):
            return timings(groups, [100, 90, 80, 60, 50, 70, 60, 70, 80])

        with self.assertWarnsRegex(RuntimeWarning, "v1 GM 到 UB"):
            result = search(inspect, measure, plan(113, 56))
        self.assertIn("warning", result["signals"][1])
        self.assertEqual(result["steps"][1]["priority"], sorted(neighbors(1)))
        self.assertEqual(result["winner"], 4)
        self.assertEqual(len(result["steps"]), 8)


class RmsSearchTests(unittest.TestCase):
    def test_randomized_ab_ba_and_independent_batches_roundtrip(self):
        groups = schedule(3, [0, 2, 4, 5], 20, 13, True)
        self.assertEqual(groups, schedule(3, [0, 2, 4, 5], 20, 13, True))
        counts = Counter(map(tuple, groups))
        costs = [10 + i for i in range(len(VARIANTS))]
        alone, pairs = split(3, groups, timings(groups, costs, alone=42))
        self.assertEqual(alone, [42] * 20)
        for other in (0, 2, 4, 5):
            self.assertEqual((counts[3, other], counts[other, 3]), (10, 10))
            self.assertEqual(pairs[other], [[13, costs[other]]] * 20)

    def test_invalid_plans_or_measurements(self):
        for rivals, batches in (([], 1), ([0], 1), ([1, 1], 1), ([9], 1), ([1], 0), ([1], 129)):
            with self.assertRaises(ValueError):
                schedule(0, rivals, batches, 3, False)
        for group, values in (([0], []), ([2, 1], [1, 2]), ([0, 0], [1, 2]),
                              ([0, 1], [1, 0]), ([0], [float("nan")]), ([0], [float("inf")])):
            with self.assertRaises(ValueError):
                split(0, [group], values)

    def test_feedback_changes_frontier_and_exhausts_grid_even_if_control_wins(self):
        def explore(costs):
            calls = []

            def inspect(v):
                calls.append(v)
                return {5: profile(mte3=30), 3: profile(scalar=50)}.get(v, profile())

            def measure(groups, label):
                self.assertTrue(label.startswith("screen-"))
                self.assertTrue(all(len(pair) == 2 for pair in groups))
                return timings(groups, costs)

            result = search(inspect, measure, plan(113, 56))
            self.assertEqual(len(calls), len(set(calls)))
            self.assertIn(result["winner"], calls)
            self.assertEqual(sorted(h["candidate"] for h in result["steps"]), list(range(1, 9)))
            return result

        result = explore([100, 90, 80, 60, 50, 70, 60, 70, 80])
        self.assertEqual(result["winner"], 4)
        steps = result["steps"]
        self.assertEqual([h["candidate"] for h in steps[:4]], [1, 5, 3, 4])
        self.assertTrue(all(h["control"] == 4 for h in steps[4:]))
        for rival in (98, 99):
            stalled = explore([100] + [rival] * 8)
            self.assertEqual(stalled["winner"], 0)
            self.assertTrue(all(h["control"] == 0 for h in stalled["steps"]))


class RmsHoldoutTests(unittest.TestCase):
    def setUp(self):
        self.frozen = fixture(3)
        self.verified = dict.fromkeys(range(len(VARIANTS)), True)
        self.groups = schedule(3, [0, 2, 4, 5], 20, 42, True)
        self.costs = [120, 110, 103, 100, 99, 104, 108, 110, 102]

    def confirm(self, alone=100):
        samples = timings(self.groups, self.costs, alone)
        return decide(self.frozen, 3, self.groups, samples, self.verified, "synthetic")

    def test_local_stop_is_not_a_physical_bound(self):
        case, report, original = self.confirm()
        result, = report["cases"]
        self.assertEqual(result["context_id"], context_id(self.frozen))
        self.assertEqual(result["timing_us"]["n"], 20)
        self.assertEqual(original, [[100, 120]] * 20)
        self.assertCountEqual([t["direction"] for t in case["search"]["trials"]],
                              ["algorithm", "tiling", "pipeline", "control"])
        self.assertEqual(result["search_action"], "STOP_SEARCH")
        self.assertEqual(result["bound_status"], "NO_BOUND")
        self.assertIsNone(result["remaining_reduction_upper"])
        self.assertFalse(report["all_listed_cases_near_bound"])

    def test_composite_control_cannot_fill_a_missing_direction(self):
        case, _, _ = self.confirm()
        trials = case["search"]["trials"]
        case["search"]["trials"] = [t for t in trials if t["direction"] != "tiling"]
        # The fixture's baselines are identical. Remove the dropped trial's
        # twenty controls from the runtime sequence as well.
        case["timing"]["ordered_baselines_us"] = [100] * 80
        self.assertEqual(evaluate(case)["search_action"], "CONTINUE")

    def test_composite_control_alone_reveals_drift(self):
        # Only the winner timings paired with v0 drift. The three neighbors
        # and independent batches all give a stable 100 us baseline.
        samples = [110 if 0 in g and v == 3 else self.costs[v] for g in self.groups for v in g]
        _, report, original = decide(self.frozen, 3, self.groups, samples, self.verified, "synthetic")
        self.assertEqual(original, [[110, 120]] * 20)
        result, = report["cases"]
        self.assertTrue(result["baseline_drift"])
        self.assertEqual(result["search_action"], "REMEASURE")

    def test_faster_original_blocks_local_stop(self):
        self.costs[0] = 95
        _, report, _ = self.confirm()
        result, = report["cases"]
        faster, = [t for t in result["trials"] if t["decision"] == "BETTER"]
        self.assertEqual((faster["direction"], faster["build"]), ("control", "demo-build/v0"))
        self.assertEqual(result["search_action"], "VALIDATE_CANDIDATE")

    def test_reuse_only_contrast_is_a_neighbor_not_an_extra_control(self):
        groups = schedule(1, [0, 2, 5, 8], 20, 17, True)
        costs = [110, 100] + [105] * 7
        case, _, original = decide(fixture(1), 1, groups, timings(groups, costs), self.verified, "synthetic")
        self.assertEqual(original, [[100, 110]] * 20)
        v0, = [t for t in case["search"]["trials"] if t["build"].endswith("/v0")]
        self.assertEqual(v0["direction"], "tiling")

    def test_credible_gain_threshold_and_drift(self):
        for cost, alone, action in ((97, 100, "VALIDATE_CANDIDATE"), (98, 100, "REMEASURE"),
                                   (99, 100, "STOP_SEARCH"), (97, 110, "REMEASURE")):
            self.costs[4] = cost
            _, report, _ = self.confirm(alone)
            result, = report["cases"]
            self.assertEqual(result["baseline_drift"], alone != 100)
            self.assertEqual(result["search_action"], action)

    def test_reject_missing_confirmation_or_bad_outputs(self):
        for i in (0, 3, 4):
            self.verified[i] = False
            with self.assertRaises(ValueError):
                self.confirm()
            self.verified[i] = True
        for rivals, n in (([0, 2, 4, 5], 19), ([2, 4, 5], 20), ([0, 2, 5], 20)):
            self.groups = schedule(3, rivals, n, 42, True)
            with self.assertRaises(ValueError):
                self.confirm()
        self.groups = schedule(3, [0, 2, 4, 5], 20, 42, True)
        self.groups.remove(next(g for g in self.groups if 2 in g))
        with self.assertRaises(ValueError):
            self.confirm()
        self.frozen = fixture(4)
        with self.assertRaisesRegex(ValueError, "版本"):
            self.confirm()

    def test_original_control_cannot_justify_local_stop(self):
        groups = schedule(0, [1], 20, 23, True)
        case, report, original = decide(fixture(0), 0, groups, timings(groups, [10, 11]),
                                        self.verified, "synthetic")
        self.assertEqual(original, [])
        self.assertTrue(case["search"]["pending"])
        self.assertEqual(report["cases"][0]["search_action"], "CONTINUE")
