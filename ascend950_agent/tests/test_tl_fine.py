"""Synthetic holdouts for opt-in fine tuning and matched FlashAttention controls."""

import tempfile
import unittest
from pathlib import Path

from ascend950_agent.evaluator import evaluate
from ascend950_agent.judge import read_case
from ascend950_agent.tests.test_tl_policy import EXAMPLES, example, record
from ascend950_agent.tl import compare, effects, limits, plan, policy


HINT = dict(experiment=dict(direction="algorithm", basis="aiv_vec_mean_us", value=5))


def confirm(design, costs, *, root=None, **options):
    ids = list(range(len(design["variants"])))
    settings = dict(seed=950, batches=32, rounds=2, device="test", frequency="test", order=ids)
    settings.update(options)
    meta = dict(aic=28, aiv=56, arch=3510, backend="pto")
    checks = {str(i): dict(status="pass", build=f"fixture/v{i}",
                           checks=[dict(dataset=dict(inputs="fixture"))]) for i in ids}
    if root is not None:
        root.mkdir()
        plan.save(root / "checks.json", dict(entries=checks, meta=meta))

    def read(label, order, frozen=None):
        return record(order, costs)

    return policy.confirmation(design, settings, meta, checks, read)


class FineThresholdTests(unittest.TestCase):
    def setUp(self):
        self.design = example("fused")
        self.costs = [100, 99] + [110] * 6

    def test_only_fresh_holdout_can_promote_sub_two_percent_gain(self):
        default = confirm(self.design, self.costs)
        self.assertNotIn("min_gain", default["case"]["context"])
        self.assertEqual(default["version"], 0)
        self.assertEqual(default["judge"]["search_action"], "STOP_SEARCH")
        self.assertEqual(compare.fastest(default), 1)

        fine = confirm(self.design, self.costs, min_gain=0.005)
        self.assertEqual(fine["screen"], default["screen"])
        self.assertEqual([(r["version"], r["action"]) for r in fine["rounds"]],
                         [(0, "VALIDATE_CANDIDATE"), (1, "STOP_SEARCH")])
        self.assertEqual(fine["case"]["context"]["min_gain"], 0.005)
        self.assertTrue(fine["complete"])
        with self.assertRaisesRegex(ValueError, "min_gain"):
            evaluate(fine["case"])

    def test_pending_reconfirmation_is_not_a_winner(self):
        result = confirm(self.design, self.costs, rounds=1, min_gain=0.005)
        self.assertEqual(result["version"], 0)
        self.assertFalse(result["complete"])
        self.assertEqual(limits.assess([result])[0]["judge"]["search_action"], "VALIDATE_CANDIDATE")

    def test_exact_threshold_needs_more_pairs(self):
        self.costs[1] = 99.5
        result = confirm(self.design, self.costs, min_gain=0.005)
        self.assertEqual([(r["version"], r["action"], r["batches"]) for r in result["rounds"]],
                         [(0, "REMEASURE", 32), (0, "REMEASURE", 64)])
        self.assertFalse(result["complete"])

    def test_reject_unsupported_threshold(self):
        with self.assertRaises(ValueError):
            confirm(self.design, self.costs, min_gain=0.01)

    def test_seed_and_numeric_format_cannot_make_reused_samples_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = []
            for seed, costs in ((950, self.costs), (951, list(map(float, self.costs)))):
                root = Path(tmp) / str(seed)
                result = confirm(self.design, costs, seed=seed, root=root)
                records.append((root, self.design, result))
            with self.assertRaisesRegex(ValueError, "重复计入"):
                compare.comparison(records)
            # A repeated seed can have the same baseline and a genuinely different contender.
            root = Path(tmp) / "remeasured"
            fresh = confirm(self.design, self.costs[:-1] + [111], seed=950, root=root)
            report = compare.comparison([records[0], (root, self.design, fresh)])
            self.assertEqual(report["distinct_seeds"], 1)
            self.assertTrue(report["same_version"])

    def test_cannot_merge_different_thresholds_even_with_same_winner(self):
        with tempfile.TemporaryDirectory() as tmp:
            def run(seed, **options):
                root = Path(tmp) / str(seed)
                costs = [100] * 7 + [100 + seed / 1000]
                result = confirm(self.design, costs, seed=seed, root=root, **options)
                return root, self.design, result

            legacy = run(950)
            explicit = run(951, min_gain=0.02)
            fine = run(952, min_gain=0.005)
            self.assertTrue(compare.comparison([legacy, explicit])["stable"])
            with self.assertRaisesRegex(ValueError, "不能合并"):
                compare.comparison([legacy, fine])


class AttentionAlphaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (EXAMPLES / "attention.py").read_text(encoding="utf-8-sig")
        cls.spec = dict(read_case(EXAMPLES / "attention.json"), experiment="attention_alpha")
        cls.initial = plan.make(cls.source, cls.spec)
        cls.pilot, _ = plan.expand(cls.initial, HINT)
        cls.design, cls.evidence = plan.expand(cls.pilot, HINT, 5)

    def test_second_round_preserves_legacy_kernels(self):
        pilot, _ = plan.expand(example("attention"), HINT)
        legacy, _ = plan.expand(pilot, HINT, 5)
        # Frozen digest of all sixteen generated sources before the alpha experiment.
        self.assertEqual(plan.signature([v["source"] for v in legacy["variants"]]),
                         "87f513e28c6c2c6798251cabe989c2d2fd22bd23bb6d05114a3ed6be5f32ab55")
        self.assertNotIn("experiment", legacy)
        self.assertEqual(self.design["scenario"], legacy["scenario"])
        self.assertEqual([len(d["variants"]) for d in (self.initial, self.pilot, self.design)], [4, 8, 24])
        self.assertEqual(self.design["variants"][:16], [dict(v, alpha_fused=False) for v in legacy["variants"]])
        self.assertEqual([v["id"] for v in self.evidence["added"]], list(range(8, 24)))
        self.assertEqual(plan.expand(self.pilot, HINT, 0)[0], self.design)

    def test_only_alpha_expression_changes_in_each_matched_pair(self):
        variants = self.design["variants"]
        old = "alpha = S.vexp(S.vsub(old, maximum, mask), mask)"
        new = "alpha = S.vexpdif(old, maximum, mask)"
        for i, j in zip([4, 5, 6, 7, 12, 13, 14, 15], range(16, 24)):
            with self.subTest(control=i, candidate=j):
                control, candidate = variants[i], variants[j]
                self.assertTrue(candidate["alpha_fused"])
                self.assertEqual(policy.direction(control, candidate), "algorithm")
                self.assertEqual(control["source"].count(old), 1)
                expected = control["source"].replace(control["symbol"], candidate["symbol"]).replace(old, new)
                self.assertEqual(candidate["source"], expected)

    def test_fine_winner_separates_single_changes_from_combinations(self):
        costs = [120] * 24
        costs[13], costs[21] = 100, 99.25
        result = confirm(self.design, costs, min_gain=0.005)
        self.assertEqual([r["version"] for r in result["rounds"]], [13, 21])
        rows = {r["version"]: r for r in effects.summarize(self.design, result)}
        self.assertEqual({i: r["changed"] for i, r in rows.items() if r["single"]},
                         {13: ["alpha_fused"], 17: ["reciprocal"], 20: ["stages"], 23: ["width"]})
        self.assertAlmostEqual(rows[13]["reduction"], 0.0075)
        for i, other in ((5, "reciprocal"), (9, "fused")):
            self.assertEqual(rows[i]["changed"], ["alpha_fused", other])
            self.assertEqual(rows[i]["direction"], "control")

    def test_profile_and_budgets_limit_extra_candidates(self):
        blocked, evidence = plan.expand(self.pilot, dict(HINT, issue="missing counters"), 5)
        self.assertEqual(blocked, self.pilot)
        self.assertEqual(evidence["added"], [])
        with self.assertRaisesRegex(ValueError, "搜索预算"):
            plan.expand(self.design, HINT, 21)
        target = dict(self.spec["target"], ub_budget_bytes=90880)
        pilot, _ = plan.expand(plan.make(self.source, dict(self.spec, target=target)), HINT)
        final, _ = plan.expand(pilot, HINT, 1)
        self.assertEqual(len(final["variants"]), 6)
        self.assertTrue(all(v["ub_bytes"] <= 90880 for v in final["variants"]))
        self.assertEqual(sum(v["alpha_fused"] for v in final["variants"]), 2)

    def test_reject_unknown_experiment_or_wrong_operator(self):
        for invalid in (None, False, "alpha", ["attention_alpha"]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                plan.make(self.source, dict(self.spec, experiment=invalid))
        spec = dict(read_case(EXAMPLES / "fused.json"), experiment="attention_alpha")
        with self.assertRaisesRegex(ValueError, "FlashAttention"):
            plan.make((EXAMPLES / "fused.py").read_text(encoding="utf-8-sig"), spec)
