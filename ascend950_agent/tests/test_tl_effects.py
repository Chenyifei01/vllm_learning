"""Exercise effects on the same designs and holdout scheduler used by replay."""

import copy
import unittest
from statistics import median

from ascend950_agent.evaluator import median_interval
from ascend950_agent.tests.test_tl_policy import example, record
from ascend950_agent.tl import plan, policy
from ascend950_agent.tl.effects import summarize


def _confirm(design, winner=0, order=None, *, reader=None, rounds=2, failed=()):
    n = len(design["variants"])
    settings = dict(seed=950, batches=32, rounds=rounds, frequency="test", device="test",
                    order=order if order is not None else list(range(n)))
    meta = dict(aiv=56, aic=28, arch=3510, backend="pto")
    checks = {str(i): dict(status="precision_error" if i in failed else "pass",
                           build=f"example/v{i}", checks=[dict(dataset=dict(inputs="fixture"))])
              for i in range(n)}

    def read(label, groups, frozen=None):
        if reader and label.startswith("confirm-"):
            return reader(label, groups)
        return record(groups, [8 if i == winner else 10 for i in range(n)])

    return policy.confirmation(design, settings, meta, checks, read)


class EffectsTests(unittest.TestCase):
    def test_changed_is_stricter_than_algorithm_direction(self):
        design = example("fused")
        result = _confirm(design, failed=(6,))
        result["judge"]["trials"].reverse()  # Decisions are keyed by build.
        initial = copy.deepcopy(result)
        rows = {t["version"]: t for t in summarize(design, result)}
        self.assertEqual(result, initial)
        self.assertEqual(set(rows), {1, 2, 3, 4, 5, 7})
        self.assertEqual(rows[2]["changed"], ["mode", "threads"])
        self.assertEqual(rows[2]["direction"], "algorithm")
        self.assertFalse(rows[2]["single"])
        self.assertEqual(rows[1]["changed"], ["stages"])
        self.assertTrue(rows[1]["single"])
        self.assertEqual(rows[1]["decision"], "BELOW_TARGET")
        self.assertAlmostEqual(rows[1]["reduction"], 0.2)
        self.assertAlmostEqual(result["judge"]["trials"][-1]["gain"]["median"], -0.25)
        self.assertEqual(summarize(design, _confirm(design, failed=range(1, 8))), [])

    def test_real_attention_plan_separates_four_factors_from_baseline(self):
        hint = dict(experiment=dict(direction="algorithm", basis="aiv_vec_mean_us", value=5))
        design, _ = plan.expand(example("attention"), hint)
        design, _ = plan.expand(design, hint, 5)
        result = _confirm(design, winner=13, order=policy.queue(design["variants"], hint))
        rows = summarize(design, result)
        self.assertEqual(len(rows), 15)
        self.assertEqual({r["version"]: r["changed"] for r in rows if r["single"]},
                         {5: ["reciprocal"], 9: ["fused"], 12: ["stages"], 15: ["width"]})
        baseline = next(r for r in rows if r["version"] == 0)
        self.assertFalse(baseline["single"])
        self.assertEqual(baseline["changed"], ["fused", "reciprocal", "stages"])

    def test_derived_bytes_do_not_turn_one_change_into_two(self):
        hint = dict(experiment=dict(direction="algorithm", basis="fixture", value=1))
        for name, expected in (("softmax", "normalize"), ("relu_matmul_relu", "reuse"),
                               ("rmsnorm", "blocks"), ("matmul_relu", "tile")):
            with self.subTest(name=name):
                design, _ = plan.expand(example(name), hint)
                rows = summarize(design, _confirm(design, winner=2 if name == "softmax" else 0))
                self.assertTrue(any(r["changed"] == [expected] and r["single"] for r in rows))

    def test_only_final_pairs_after_promotion(self):
        design = example("fused")

        def read(label, groups):
            return record(groups, [9, 7] + [10] * 6 if label == "confirm-0" else [10, 8] + [11] * 6)

        first = _confirm(design, reader=read, rounds=1)
        row = summarize(design, first)[0]
        self.assertFalse(first["complete"])
        self.assertEqual(row["decision"], "BETTER")
        self.assertAlmostEqual(row["reduction"], 1 - 9 / 7)
        final = _confirm(design, reader=read)
        self.assertEqual(final["version"], 1)
        row = summarize(design, final)[0]
        self.assertEqual((row["version"], row["pairs"], row["winner_us"], row["other_us"]), (0, 32, 8, 10))
        self.assertAlmostEqual(row["reduction"], 0.2)

    def test_uses_pairwise_ratios_and_adjusted_interval(self):
        design = example("fused")

        def read(label, groups):
            # Keep independent samples distinct from the matched baseline.
            rows = []
            for j, group in enumerate(groups):
                for i in group:
                    us = 10 if len(group) == 1 else (8 + j / 100 if i == 0 else 12 - j / 200)
                    rows.append([i, us])
            return dict(groups=groups, rows=rows)

        result = _confirm(design, reader=read, rounds=1)
        row = summarize(design, result)[0]
        pairs = result["case"]["search"]["trials"][0]["pairs_us"]
        reductions = [1 - x / y for x, y in pairs]
        self.assertEqual(row["winner_us"], median(x for x, _ in pairs))
        self.assertNotEqual(row["winner_us"], result["judge"]["timing_us"]["median"])
        self.assertEqual(row["reduction"], median(reductions))
        self.assertNotEqual(row["reduction"], 1 - row["winner_us"] / row["other_us"])
        self.assertEqual(row["interval"], median_interval(reductions, result["interval_alpha"])["interval"])
        self.assertNotEqual(row["interval"], median_interval(reductions)["interval"])

    def test_rejects_incomplete_or_misbound_evidence(self):
        design = example("fused")
        original = _confirm(design)

        def replace_pair(pair):
            def edit(result, trial):
                trial["pairs_us"][0] = pair
            return edit

        for edit in (lambda r, t: r.update(interval_alpha=0),
                     lambda r, t: r["rounds"].clear(),
                     lambda r, t: r["case"]["timing"].update(holdout=False),
                     lambda r, t: r["judge"]["trials"].pop(),
                     lambda r, t: r["valid"].append(3),
                     lambda r, t: t.update(base="other/v0"),
                     lambda r, t: t.update(build="example/v3"),
                     lambda r, t: t.update(record="screen-v1.json"),
                     lambda r, t: t.update(correct=False),
                     lambda r, t: t.update(direction="control"),
                     lambda r, t: t["pairs_us"].pop(),
                     replace_pair(None), replace_pair([1]), replace_pair([float("nan"), 2]),
                     replace_pair([1, 0])):
            result = copy.deepcopy(original)
            edit(result, result["case"]["search"]["trials"][0])
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                summarize(design, result)
