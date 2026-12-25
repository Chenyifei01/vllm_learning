"""Offline failure diagnosis can explain a capture, never make it usable."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ascend950_agent.judge import read_case
from ascend950_agent.tests.test_tl_attention_replay import _simulate
from ascend950_agent.tests.test_tl_replay import changed
from ascend950_agent.tl import feedback
from ascend950_agent.tl.__main__ import main
from ascend950_agent.tl.capture_failure import explain
from ascend950_agent.tl.plan import save
from ascend950_agent.tl.replay import replay


class CaptureFailure(unittest.TestCase):
    def simulate(self, stage):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name) / "seed-950"
        with patch("subprocess.run", side_effect=AssertionError("offline only")), self.assertRaisesRegex(
                ValueError, "MIX 采集 4 次"):
            _simulate(root, tail=True, fail_capture=stage)
        return root

    def test_single_failure_under_series_is_read_only(self):
        root = self.simulate("config.json")
        save(root.parent / "failure.json", dict(code="MIX_PROFILE", action="stop"))
        before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
        output = io.StringIO()
        with patch.object(sys, "argv", ["tl", "debug", str(root.parent)]), redirect_stdout(output):
            main()
        report = json.loads(output.getvalue())
        self.assertNotIn("private launch log", output.getvalue())
        self.assertEqual((report["phase"], report["stage"], report["seed"]), ("baseline", "profile-v0", 950))
        self.assertEqual(report["action"], "stop")
        self.assertTrue(report["diagnostic_only"])
        self.assertEqual([a["reason"] for a in report["attempts"]], ["ZERO_TIME"] * 4)
        self.assertEqual(report["attempts"][0]["field"], "aic_cube_time(us)")
        self.assertEqual(before, {f: f.read_bytes() for f in root.rglob("*") if f.is_file()})
        (root.parent / "seed-951").mkdir()
        save(root.parent / "seed-951/failure.json", {})
        with self.assertRaisesRegex(ValueError, "单个失败种子"):
            explain(root.parent)

    def test_reject_modified_profiles_launch_and_manifest(self):
        root = self.simulate("config.json")
        attempts = read_case(root / "failure.json")["attempts"]
        for name, keys, value in (
                ("profile-v0-first/PipeUtilization.csv", (), b"bad"),
                ("profile-v0-attempt-2/profile.log", (), b"bad"),
                ("profile-v0/diagnosis.json", ("issue",), "different"),
                ("launch-v0.json", ("entry", "build"), "different"),
                ("failure.json", ("attempts",), attempts[::-1]),
                ("failure.json", ("attempts",), [dict(attempts[0], record="../x"), *attempts[1:]]),
                ("failure.json", ("stage",), "profile-v2"),
                ("failure.json", ("stage",), "profile-v0/../x"),
                ("v0.py", (), b"raise AssertionError")):
            with self.subTest(file=name), changed(root / name, *keys, value=value), self.assertRaises(ValueError):
                explain(root)

    def test_follow_up_failure_below_outer_manifest(self):
        root = self.simulate("config.json")
        series = root.parent
        save(series / "failure.json", dict(code="MIX_PROFILE", action="stop"))
        child = series / "follow-up"
        child.mkdir()
        root.rename(child / root.name)
        self.assertEqual(explain(series), explain(child))
        (child / root.name).rename(child / "seed-42")
        with self.assertRaisesRegex(ValueError, "输入种子"):
            explain(series)

    def test_explore_and_final_require_matching_selection(self):
        for stage, phase, folder in ((feedback.EXPLORATION, "explore", "explore"), ("settings.json", "final", ".")):
            with self.subTest(phase=phase):
                root = self.simulate(stage)
                info = explain(root)
                self.assertEqual(info["phase"], phase)
                self.assertEqual(info["stage"], "profile-v" + str(read_case(root / folder / "result.json")["version"]))
                self.assertNotIn("version", info)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    replay(root)
                with changed(root / folder / "result.json", "version", value=0), self.assertRaises(ValueError):
                    explain(root)
