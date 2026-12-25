"""Offline frontier CLI, evidence replay and bounded follow-up with synthetic timings."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ascend950_agent.judge import read_case
from ascend950_agent.tests.test_tl_cv_replay import profile
from ascend950_agent.tests.test_tl_limits import resource
from ascend950_agent.tests.test_tl_policy import EXAMPLES, record
from ascend950_agent.tests.test_tl_replay import changed, simulate
from ascend950_agent.tl import __main__ as cli
from ascend950_agent.tl import feedback, frontier, pipeline, plan, policy
from ascend950_agent.tl.export import deliver


def invoke(*args):
    output = io.StringIO()
    with patch.object(sys, "argv", ["tl", *map(str, args)]), redirect_stdout(output):
        cli.main()
    return output.getvalue()


def attention(root, seed, source, spec, *, winner=13, us=10.0):
    """Use real candidate generation, paired confirmation and MIX counters after the replay boundary."""
    hint = dict(experiment=dict(direction="algorithm", basis="aiv_vec_mean_us", value=8))
    design = plan.expand(plan.load(source, spec), hint)[0]
    design = plan.expand(design, hint, 5)[0]
    order = list(range(len(design["variants"])))
    settings = dict(seed=seed, batches=32, rounds=2, device="fixture", frequency="fixed", order=order)
    meta = dict(runtime_soc="Ascend950DT_fixture", aiv=56, aic=28, arch=3510, backend="pto")
    checks = {str(i): dict(status="pass", build=f"fixture/v{i}",
                           checks=[dict(dataset=dict(inputs="fixture"))]) for i in order}
    costs = [20.0] * len(order)
    costs[0 if winner else 1] += seed / 1e6
    costs[winner] = us
    result = policy.confirmation(design, settings, meta, checks, lambda _, groups, frozen=None: record(groups, costs))
    root.mkdir()
    (root / "golden.txt").write_bytes(source.read_bytes())
    (root / "spec.json").write_bytes(spec.read_bytes())
    plan.save(root / "config.json", dict(protocol=feedback.PROTOCOL))
    plan.save(root / "feedback.json", dict(winner=5))
    plan.save(root / "checks.json", dict(entries=checks, meta=meta))
    plan.save(root / "timing-digests.json", {})
    for i in {0, 5, winner}:
        folder = root / f"profile-v{i}"
        folder.mkdir()
        profile(folder, design["variants"][i])
        plan.save(folder / "diagnosis.json", pipeline.diagnostic(design, root, i))
    return root, design, result


class FrontierTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        blocked = patch("subprocess.run", side_effect=AssertionError("offline only"))
        blocked.start()
        self.addCleanup(blocked.stop)
        self.source, self.spec = EXAMPLES / "attention.py", EXAMPLES / "attention.json"

    def test_verified_export_and_analysis_replayed_on_each_check(self):
        root, out = self.base / "pointwise", self.base / "analysis"
        design, result = simulate(root)
        dest = deliver(root, design, result)
        (root / "smoke.log").write_text("PASS (8, 64)\n", encoding="utf-8")
        plan.save(root / "verified.json", dict(version=result["version"], directory=dest.name,
                                               context_id=result["judge"]["context_id"]))
        report = json.loads(invoke("frontier", root, "--out", out))
        self.assertEqual(report["decision"], "REPEAT")
        self.assertIsNone(report["required_us"])
        self.assertEqual(report, json.loads(invoke("frontier", root, "--verify", out)))
        self.assertEqual(report, read_case(out / "frontier.json"))
        self.assertIn("FixtureSquare", (out / "report.md").read_text(encoding="utf-8"))
        for path, keys, value in (
            (out / "frontier.json", ("decision",), "NEAR_BOUND"),
            (out / "report.md", (), b"altered"),
            (out / "limits.json", ("schema",), "altered"),
            (dest / "solution.py", (), b"pass\n"),
            (root / "confirm-0.json", ("rows", 0, 1), 123.0),
        ):
            with self.subTest(path=path), changed(path, *keys, value=value), self.assertRaises(ValueError):
                frontier.analyze([root], verify=out)
        plan.save(out / "next-spec.json", {})
        with self.assertRaises(ValueError):
            frontier.analyze([root], verify=out)
        with self.assertRaises(ValueError):
            frontier.analyze([root, root])

    def test_independent_seeds_and_consistent_selection_required(self):
        first = attention(self.base / "a", 950, self.source, self.spec)
        for name, seed, options, state in (
            ("same-seed", 950, dict(us=10.1), "REPEAT"),
            ("spread", 2027, dict(us=11.0), "REMEASURE"),
            ("different", 2027, dict(winner=9), "REMEASURE"),
        ):
            with self.subTest(name=name):
                second = attention(self.base / name, seed, self.source, self.spec, **options)
                report, _ = frontier._build([first, second], None)
                self.assertEqual(report["decision"], state)
                self.assertIsNone(report["next_experiment"])
                self.assertIsNone(report["required_us"])
        second = attention(self.base / "threshold", 2027, self.source, self.spec)
        second[2]["case"]["context"]["min_gain"] = 0.005
        with self.assertRaises(ValueError):
            frontier._build([first, second], None)

    def test_follow_up_requires_clean_profile_and_isolated_gain_in_every_run(self):
        records = [attention(self.base / str(seed), seed, self.source, self.spec) for seed in (950, 2027)]
        root, design, _ = records[-1]
        report, _ = frontier._build(records, None)
        self.assertEqual(report["next_experiment"], "attention_alpha")
        runs = report["runs"]
        effect = next(x for x in runs[-1]["effects"] if x["changed"] == ["fused"])
        self.assertEqual((effect["version"], effect["interval"]), (9, [0.5, 0.5]))
        for change in (dict(single=False), dict(interval=None), dict(interval=[0, 0.5])):
            with self.subTest(change=change), patch.dict(effect, change):
                self.assertIsNone(frontier._next(design, runs, "SEARCH_ONLY"))
        with patch.dict(runs[-1]["parameters"], fused=False):
            self.assertIsNone(frontier._next(design, runs, "SEARCH_ONLY"))
        with changed(root / "profile-v13/diagnosis.json", "issue", value="missing counters"):
            issue, _ = frontier._build(records, None)
            self.assertIsNone(issue["next_experiment"])
            self.assertFalse(issue["runs"][-1]["uncovered_reduction_us"])
        (root / "timing-digests.json").unlink()
        legacy, _ = frontier._build(records, None)
        self.assertEqual(legacy["decision"], "COLLECT_EVIDENCE")
        self.assertIsNone(legacy["next_experiment"])

    def test_physical_bounds_must_cover_both_seeds(self):
        records = [attention(self.base / str(seed), seed, self.source, self.spec) for seed in (950, 2027)]
        roots = [row[0] for row in records]
        report, terms = frontier._build(records, None)
        self.assertEqual(report["decision"], "SEARCH_ONLY")
        self.assertIsNone(report["remaining_upper"])
        self.assertEqual((report["required_us"], report["compatible_us"]), (9.5, 10.0))
        a, b = terms["runs"]
        for run in (a, b):
            run["resources"] = [resource(run, kind="reference", work=9.6, interval_us=[9.5, 9.7])]
        reference, _ = frontier._build(records, terms)
        self.assertEqual(reference["decision"], "SEARCH_ONLY")
        self.assertIsNone(reference["remaining_upper"])
        a["resources"] = [resource(a, work=9.6)]
        self.assertEqual(frontier._build(records, terms)[0]["decision"], "SEARCH_ONLY")
        for work, state in ((11, "AUDIT_MODEL"), (8, "GAP_UNRESOLVED"), (9.8, "NEAR_BOUND")):
            with self.subTest(work=work):
                for run in (a, b):
                    run["resources"] = [resource(run, work=work)]
                report, _ = frontier._build(records, terms)
                self.assertEqual(report["decision"], state)
                self.assertEqual(report["next_experiment"], "attention_alpha" if work == 8 else None)
        a["resources"] = [resource(a, work=9.6)]
        out, evidence = self.base / "bound", self.base / "terms.json"
        plan.save(evidence, terms)
        with patch.object(frontier, "checked_runs", return_value=records):
            result = json.loads(invoke("frontier", *roots, "--limits", evidence, "--out", out))
            self.assertEqual(result, json.loads(invoke("frontier", *roots, "--verify", out)))
        self.assertAlmostEqual(result["remaining_upper"], 0.04)
        self.assertFalse((out / "next-spec.json").exists())

    def test_run_help_describes_fine_search(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["tl", "run", "--help"]), redirect_stdout(output), self.assertRaises(SystemExit) as exit:
            cli.main()
        self.assertEqual(exit.exception.code, 0)
        self.assertIn("0.5%", output.getvalue())

    def test_follow_up_requires_distinct_seeds_and_stops_after_one_experiment(self):
        out, records = self.base / "search", {}

        def run(args):
            records[args.out] = attention(args.out, args.seed, args.source, args.spec)

        args = ("run", self.source, "--spec", self.spec, "--out", out, "--device", "fixture",
                "--frequency", "fixed", "--seed", 950, "--follow-up")
        with patch.object(cli, "run_once", side_effect=run) as calls, \
                patch.object(frontier, "checked_runs", side_effect=lambda roots: [records[r] for r in roots]):
            for extra in ((), ("--repeat-seed", 950)):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    invoke(*args, *extra)
            calls.assert_not_called()
            self.assertFalse(out.exists())
            invoke(*args, "--repeat-seed", 2027)
            roots = [out / f"seed-{seed}" for seed in (950, 2027)]
            report = frontier.analyze(roots, verify=out / "frontier")
            pick = json.loads(invoke("select", "--parent", *roots, "--child",
                                     *(out / "follow-up" / p.name for p in roots),
                                     "--verify", out / "selection"))
            self.assertEqual((pick["decision"], pick["selected_version"]), ("KEEP", 13))
            spec = out / "frontier/next-spec.json"
            self.assertEqual(read_case(spec), dict(read_case(self.spec), experiment="attention_alpha"))
            with changed(spec, "experiment", value="other"), self.assertRaises(ValueError):
                frontier.analyze(roots, verify=out / "frontier")
        self.assertEqual([(c.args[0].seed, c.args[0].follow_up) for c in calls.call_args_list],
                         [(950, True), (2027, True), (950, False), (2027, False)])
        self.assertEqual(read_case(out / "comparison.json"), report["comparison"])
        self.assertEqual([p["version"] for p in report["runs"][0]["profiles"]], [0, 5, 13])
        self.assertIn("aiv", report["runs"][0]["uncovered_reduction_us"])
        follow = read_case(out / "follow-up/frontier/frontier.json")
        self.assertEqual(follow["decision"], "SEARCH_ONLY")
        self.assertIsNone(follow["next_experiment"])
        self.assertGreater(follow["runs"][0]["candidates"], report["runs"][0]["candidates"])
        self.assertFalse((out / "follow-up/frontier/next-spec.json").exists())

    def test_requested_follow_up_skipped_on_unstable_winner(self):
        out, records = self.base / "unstable", {}

        def run(args):
            winner = 13 if args.seed == 950 else 9
            records[args.out] = attention(args.out, args.seed, args.source, args.spec, winner=winner)

        with patch.object(cli, "run_once", side_effect=run) as calls, \
                patch.object(frontier, "checked_runs", side_effect=lambda roots: [records[r] for r in roots]):
            invoke("run", self.source, "--spec", self.spec, "--out", out, "--device", "fixture",
                   "--frequency", "fixed", "--seed", 950, "--repeat-seed", 2027, "--follow-up")
        self.assertEqual(calls.call_count, 2)
        self.assertEqual(read_case(out / "frontier/frontier.json")["decision"], "REMEASURE")
        self.assertFalse((out / "frontier/next-spec.json").exists())
        self.assertFalse((out / "follow-up").exists())
