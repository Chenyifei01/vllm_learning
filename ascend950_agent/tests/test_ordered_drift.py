"""Synthetic measurements. No devices or actual performance claims."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ascend950_agent.evaluator import context_id, evaluate
from ascend950_agent.judge import run
from ascend950_agent.offline.memory import remember
from ascend950_agent.rmsnorm import board
from ascend950_agent.rmsnorm.policy import decide, freeze, ordered_baselines, rivals_for
from ascend950_agent.rmsnorm.replay import replay
from ascend950_agent.tests.test_rms_board import emulate


def fixture():
    meta = dict(aiv=56, device="fixture", frequency="fixed", soc="Ascend950DT")
    return freeze(3, 113, meta, "fixture-build", "fixture-input", "fixture-golden")


def confirm(*, last=100, faster=None, scope="all"):
    v = 3
    groups, samples = [], []
    for batch in range(20):
        base = last if batch >= 15 else 100
        groups.append([v])
        samples.append(base)
        for rival in rivals_for(v, scope):
            order = [rival, v] if batch % 2 else [v, rival]
            groups.append(order)
            candidate = base * (0.9 if rival == faster else 1.1)
            samples.extend(base if i == v else candidate for i in order)
    return decide(fixture(), v, groups, samples, dict.fromkeys(range(9), True), "fixture")


class OrderedDriftTests(unittest.TestCase):
    def test_ab_ba_extraction_and_invalid_samples(self):
        groups = [[3], [0, 3], [3, 1], [3]]
        samples = [9, 30, 11, 12, 22, 10]
        self.assertEqual(ordered_baselines(3, groups, samples), [9, 11, 12, 10])
        for g, s in ((groups, samples[:-1]), (groups, samples + [10]), ([[3, 3]], [2, 3]),
                     ([[1]], [2]), ([[1, 3]], [2, -1])):
            with self.assertRaises(ValueError):
                ordered_baselines(3, g, s)

    def test_full_confirmation_includes_nonlocal_challengers(self):
        case, report, _ = confirm(faster=6)
        self.assertEqual(len(case["search"]["trials"]), 8)
        result, = report["cases"]
        self.assertEqual(result["ordered_drift"]["n"], 180)
        self.assertEqual(result["ordered_drift"]["status"], "OK")
        trial, = [t for t in result["trials"] if t["decision"] == "BETTER"]
        self.assertEqual(trial["direction"], "control")
        self.assertTrue(trial["build"].endswith("/v6"))
        self.assertEqual(result["search_action"], "VALIDATE_CANDIDATE")
        with self.assertRaises(ValueError):
            confirm(scope="neighbors")

    def test_time_order_detects_shared_drift_and_blocks_experience(self):
        case, report, _ = confirm(last=110)
        result, = report["cases"]
        self.assertEqual(result["timing_us"]["median"], 100)
        self.assertTrue(all(t["base_us"]["median"] == 100 for t in result["trials"]))
        stats = result["ordered_drift"]
        self.assertEqual((stats["status"], stats["window"]), ("DRIFT", 45))
        self.assertEqual((stats["first_us"], stats["last_us"]), (100, 110))
        self.assertAlmostEqual(stats["spread"], 0.1)
        self.assertTrue(result["baseline_drift"])
        self.assertEqual(result["search_action"], "REMEASURE")
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            remember(Path(tmp), case, build="fixture-build/v2", change="a", hypothesis="b", family="reduction")

    def test_threshold_both_directions_and_missing_data(self):
        for last, status in ((105, "OK"), (105.1, "DRIFT"), (95, "DRIFT"), (96, "OK")):
            case, report, _ = confirm(last=last)
            self.assertEqual(report["cases"][0]["ordered_drift"]["status"], status)
        ordered = case["timing"].pop("ordered_baselines_us")
        with self.assertRaises(ValueError):
            evaluate(case)
        for bad in (ordered[:-1], ordered + [100], [96] + ordered[1:],
                    [True] + ordered[1:], [float("nan")] + ordered[1:], None):
            case["timing"]["ordered_baselines_us"] = bad
            with self.assertRaises(ValueError):
                evaluate(case)

    def test_drift_prevents_near_bound(self):
        case = fixture()
        del case["context"]["confirmation_scope"]
        key = context_id(case)
        raw = [100] * 15 + [106] * 5
        case["verification"] = dict(context_id=key, passed=True, record="fixture")
        case["timing"] = dict(context_id=key, independent=True, holdout=True, record="fixture",
                              samples_us=raw, ordered_baselines_us=raw)
        case["resources"] = [dict(context_id=key, kind="bound", resource="fixture", work=96,
                                  per_us=1, unit="B", soc="Ascend950DT", scope="acl_event_batch",
                                  cache="warm", source="fixture", basis="physical", necessity="fixture",
                                  capacity="fixture", reviewer="fixture")]
        result = evaluate(case)
        self.assertEqual(result["search_action"], "REMEASURE")
        self.assertFalse(result["eligible_near_bound"])
        self.assertIsNone(result["remaining_reduction_upper"])
        case["timing"].update(samples_us=[100] * 19, ordered_baselines_us=[100] * 19)
        self.assertEqual(evaluate(case)["ordered_drift"]["status"], "INSUFFICIENT")

    @patch("ascend950_agent.rmsnorm.board.shutil.which", return_value="fixture")
    @patch.object(board.Session, "command", emulate)
    def test_replay_legacy_run_without_ordered_fields(self, _which):
        def old_freeze(*args):
            frozen = freeze(*args)
            del frozen["context"]["baseline_protocol"], frozen["context"]["confirmation_scope"]
            return frozen

        def old_decide(*args):
            case, _, original = decide(*args)
            del case["timing"]["ordered_baselines_us"]
            return case, run([case], []), original

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "legacy"
            args = SimpleNamespace(device="fixture", frequency="fixed", soc="Ascend950DT",
                                   rows=9, batches=24, seed=123, out=out)
            with patch.object(board, "freeze", old_freeze), patch.object(board, "decide", old_decide), \
                    patch.object(board, "rivals_for", lambda v: rivals_for(v, "neighbors")), \
                    contextlib.redirect_stderr(io.StringIO()):
                legacy = board.collect(args)
            self.assertNotIn("ordered_drift", legacy["cases"][0])
            self.assertEqual(len(legacy["cases"][0]["trials"]), 4)
            self.assertEqual(replay(out), legacy)
