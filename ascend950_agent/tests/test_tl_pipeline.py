"""Process boundaries, optional diagnostics and cross-seed decisions without a device."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from ascend950_agent.tl import pipeline
from ascend950_agent.tl.compare import compare
from ascend950_agent.tl.__main__ import main


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def launch(self, traces):
        def fake(args, stdout, **kwargs):
            stdout.write(traces.pop(0).encode())
            return subprocess.CompletedProcess(args, 0)
        with patch.object(subprocess, "run", side_effect=fake), patch.object(pipeline.time, "sleep"):
            pipeline.launch(self.folder, "profile-v0", ["msopprof"])

    def test_child_error_detected_even_after_successful_profiler_exit(self):
        error = "SetDevice(device), error code is 507033\nGet profiling data failed"
        self.launch([error, "ok"])
        self.assertEqual((self.folder / "profile-v0.init-1.log").read_text(), error)
        self.assertEqual((self.folder / "profile-v0.log").read_text(), "ok")

    def test_partial_profile_never_retried(self):
        traces = ["compile v0\nSetDevice failed, error code is 507033\nGet profiling data failed", "ok"]
        with self.assertRaises(ValueError):
            self.launch(traces)
        self.assertEqual(traces, ["ok"])
        self.assertEqual(json.loads((self.folder / "failure.json").read_text(encoding="utf8"))["code"], "DEVICE_SETUP")

    def test_busy_device_blocks_launch(self):
        hw = "Chip Info | Ascend 950DT_9574 V120\nArch Info | 3510"
        status = "health | Healthy |\nAI Core Usage (%) | 12 |"
        results = [subprocess.CompletedProcess([], 0, t) for t in (hw, status)]
        with patch.dict("os.environ", TILELANG_DEFAULT_TARGET="pto"), patch.object(pipeline.shutil, "which", return_value="tool"), \
                patch.object(subprocess, "run", side_effect=results), self.assertRaises(ValueError):
            pipeline.probe()

    def test_dual_run_uses_distinct_output_directories(self):
        root = self.folder / "new"
        cmd = ["tl", "run", "source", "--spec", "spec", "--out", str(root), "--device", "test",
               "--frequency", "default", "--repeat-seed", "42"]
        with patch("sys.argv", cmd), patch("ascend950_agent.tl.__main__.run_once") as run, \
                patch("ascend950_agent.tl.frontier.analyze", return_value={
                    "comparison": {"advice": "done"}, "decision": "SEARCH_ONLY", "advice": "done"}) as assess:
            main()
        self.assertEqual([c.args[0].seed for c in run.call_args_list], [950, 42])
        self.assertEqual([c.args[0].out.name for c in run.call_args_list], ["seed-950", "seed-42"])
        self.assertTrue((root / "comparison.json").exists())
        assess.assert_called_once_with([root / "seed-950", root / "seed-42"], out=root / "frontier")

    def test_conflicting_winner_or_cross_run_shift_prevents_stable_selection(self):
        ctx = dict(device="test", frequency="default", cache="warm", scope="graph", repeats=32, warmup=3)
        def row(i, cost, seed):
            return {}, dict(case=dict(context=dict(ctx, seed=seed), timing=[seed]),
                            version=i, complete=True, judge=dict(timing_us=dict(median=cost),
                            trials=[dict(build="sha/v2", gain=dict(median=0.01))], search_action="STOP_SEARCH"))
        for version, cost, stable in ((1, 10, True), (0, 10, False), (1, 11, False)):
            with patch("ascend950_agent.tl.compare.replay", side_effect=[row(1, 10, 1), row(version, cost, 2)]), \
                    patch("ascend950_agent.tl.compare.verify_export"), \
                    patch("ascend950_agent.tl.compare.read_case", return_value={"entries": {}, "meta": {}}):
                report = compare([self.folder, self.folder])
                self.assertEqual(report["stable"], stable)
                self.assertEqual(report["runs"][0]["best_paired"], 2)
