"""Rebuild both searches with synthetic holdouts after the verified replay boundary."""

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from ascend950_agent.judge import read_case
from ascend950_agent.tests.test_tl_frontier import attention
from ascend950_agent.tests.test_tl_policy import EXAMPLES, record
from ascend950_agent.tests.test_tl_replay import changed
from ascend950_agent.tl import frontier, plan, policy, selection


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name)
        spec = EXAMPLES / "attention.json"
        extra = cls.base / "extra.json"
        plan.save(extra, dict(read_case(spec), experiment="attention_alpha"))
        cls.captures = {}

        def capture(name, source_spec, winner, us):
            roots = []
            for seed in (950, 2027):
                root = cls.base / f"{name}-{seed}"
                cls.captures[root] = attention(root, seed, EXAMPLES / "attention.py", source_spec,
                                               winner=winner, us=us)
                roots.append(root)
            return roots

        cls.parents = capture("original", spec, 13, 8)
        cls.children = capture("matched", extra, 21, 10)
        cls.unchanged = capture("same", extra, 13, 10)
        cls.combined = capture("combined", extra, 17, 10)

    def setUp(self):
        self.records = self.captures.copy()
        check = patch.object(frontier, "checked_runs", side_effect=lambda roots: [self.records[p] for p in roots])
        self.checked = check.start()
        self.addCleanup(check.stop)

    def remeasure(self, root, *, min_gain=0.02, winner_us=95, weak_pairs=0, **options):
        _, design, result = self.captures[root]
        checks = read_case(root / "checks.json")
        order = result["valid"]
        winner = result["version"]
        settings = dict(order=order, min_gain=min_gain, seed=result["case"]["context"]["seed"],
                        frequency="fixed", device="fixture", batches=32, rounds=2)
        settings.update(options)

        def read(label, groups, frozen=None):
            costs = [120] * len(order)
            costs[0] += settings["seed"] / 1e6
            costs[13] = 100
            costs[winner] = winner_us if frozen else 90
            data = record(groups, costs)
            if frozen and weak_pairs:
                controls = [row for row in data["rows"] if row[0] == 13]
                for row in controls[:weak_pairs]:
                    row[1] = winner_us + 0.1
            return data

        updated = policy.confirmation(design, settings, checks["meta"], checks["entries"], read)
        self.records[root] = root, design, updated

    def test_adoption_uses_only_follow_up_pairs_and_can_be_reverified(self):
        # The first search measured 8 us. The follow-up remeasured v13 at 20 us vs v21 at 10 us.
        out = self.base / "selection"
        report = selection.analyze(self.parents, self.children[::-1], out=out)
        self.assertEqual((report["decision"], report["parent_version"], report["selected_version"]),
                         ("ADOPT", 13, 21))
        self.assertEqual([r["seed"] for r in report["runs"]], [950, 2027])
        for row in report["runs"]:
            self.assertEqual(row["changed"], ["alpha_fused"])
            self.assertEqual((row["pairs"], row["interval"], row["reduction"]), (32, [0.5, 0.5], 0.5))
        self.assertEqual(read_case(out / "selection.json"), report)
        self.assertIn("50.000%", (out / "report.md").read_text(encoding="utf-8"))
        self.assertEqual(selection.analyze(self.parents[::-1], self.children, verify=out), report)
        self.assertEqual(self.checked.call_count, 4)
        self.assertEqual(report["selected_from"], "child")
        self.assertIn("tl_attention_v21", (out / "selected/solution.py").read_text(encoding="utf-8"))
        for name, keys, value in (("selection.json", ("decision",), "KEEP"), ("report.md", (), b"edited"),
                                  ("selected/solution.py", (), b"edited"), ("selected/test_solution.py", (), b"")):
            with changed(out / name, *keys, value=value), self.assertRaises(ValueError):
                selection.analyze(self.parents, self.children, verify=out)
        with changed(self.parents[0] / "timing-digests.json", value=b'{"screen-v1":"edited"}'):
            with self.assertRaises(ValueError):
                selection.analyze(self.parents, self.children, verify=out)
        self.remeasure(self.children[0], winner_us=99)
        with self.assertRaises(ValueError):
            selection.analyze(self.parents, self.children, verify=out)

    def test_same_winner_combined_change_and_unstable_winners(self):
        mixed = [self.children[0], self.unchanged[1]]
        for roots, state in ((self.unchanged, "KEEP"), (self.combined, "REVIEW"), (mixed, "REVIEW")):
            with self.subTest(roots=roots):
                report = selection.analyze(self.parents, roots)
                self.assertEqual((report["decision"], report["selected_version"]), (state, 13))
        with changed(self.children[0] / "profile-v21/diagnosis.json", "issue", value="incomplete"):
            self.assertEqual(selection.analyze(self.parents, self.children)["decision"], "REVIEW")

    def test_each_seed_must_strictly_clear_the_frozen_threshold(self):
        for threshold, us, state in ((0.02, 99, "KEEP"), (0.005, 99, "ADOPT")):
            for root in self.parents + self.children:
                self.remeasure(root, min_gain=threshold, winner_us=us)
            report = selection.analyze(self.parents, self.children)
            self.assertEqual(report["decision"], state)
        self.remeasure(self.children[1], min_gain=0.005, winner_us=99.5)
        report = selection.analyze(self.parents, self.children)
        self.assertEqual([r["passed"] for r in report["runs"]], [True, False])
        self.assertEqual((report["decision"], report["selected_version"]), ("REVIEW", 13))

    def test_strong_median_with_uncertain_lower_bound_does_not_promote(self):
        self.remeasure(self.children[0])
        self.remeasure(self.children[1], weak_pairs=10)
        report = selection.analyze(self.parents, self.children)
        self.assertEqual((report["decision"], report["selected_version"]), ("REVIEW", 13))
        weak = report["runs"][1]
        self.assertAlmostEqual(weak["reduction"], 0.05)
        self.assertLess(weak["interval"][0], weak["min_gain"])

    def test_require_matched_seeds_environment_and_eligible_parent(self):
        with self.assertRaises(ValueError):
            selection.analyze(self.parents[:1], self.children)
        with self.assertRaises(ValueError):
            selection.analyze(self.parents, [self.children[0]] * 2)
        with changed(self.parents[0] / "profile-v13/diagnosis.json", "issue", value="incomplete"):
            with self.assertRaisesRegex(ValueError, "跟进条件"):
                selection.analyze(self.parents, self.children)
        self.remeasure(self.children[0], seed=42)
        with self.assertRaisesRegex(ValueError, "种子不匹配"):
            selection.analyze(self.parents, self.children)
        for options in (dict(device="other"), dict(min_gain=0.005)):
            for root in self.children:
                self.remeasure(root, **options)
            with self.assertRaisesRegex(ValueError, "计时条件"):
                selection.analyze(self.parents, self.children)

    def test_partition_changes_are_not_alpha_only(self):
        root, design, result = self.captures[self.children[0]]
        with patch.dict(result["case"]["context"], blocks=1):
            with self.assertRaisesRegex(ValueError, "分块数"):
                selection._environment((root, design, result), 16)
        run = dict(seed=950, version=29, min_gain=0.005, alpha=0.001, parameters=dict(alpha_fused=True),
                   profiles=[dict(version=29, issue=None)],
                   effects=[dict(version=13, single=False, changed=["alpha_fused", "blocks"], pairs=64,
                                 interval=[0.1, 0.12], reduction=0.11)])
        rows = [selection._paired(13, dict(run, seed=s)) for s in (950, 2027)]
        follow = dict(decision="SEARCH_ONLY", comparison=dict(stable=True))
        self.assertFalse(rows[0]["passed"])
        self.assertEqual(selection._decision(13, follow, rows)[0], "REVIEW")

    def test_every_original_source_and_build_must_survive(self):
        for field in ("source", "build"):
            with self.subTest(field=field), ExitStack() as stack:
                for root in self.children:
                    if field == "source":
                        variant = self.records[root][1]["variants"][0]
                        stack.enter_context(patch.dict(variant, source="edited"))
                    else:
                        stack.enter_context(changed(root / "checks.json", "entries", "0", "build", value="other/v0"))
                with self.assertRaisesRegex(ValueError, "源码|构建"):
                    selection.analyze(self.parents, self.children)
