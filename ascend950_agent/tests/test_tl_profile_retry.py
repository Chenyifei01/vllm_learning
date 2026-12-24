"""Retain suspect Softmax counter samples without replaying timing batches."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ascend950_agent.tests.test_tl_replay import changed, profile
from ascend950_agent.tl import pipeline
from ascend950_agent.tl.plan import expand, make, save


class ProfileRetry(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.design = make("def golden(x): return x.softmax(-1)",
                           dict(operator="Softmax", inputs={"x": dict(shape=[4, 128], dtype="fp32")},
                                target=dict(soc="Ascend950DT", aiv=1, ub_budget_bytes=8192)))

    def collect(self, volumes):
        def once(root, design, i):
            save(root / "launch-v0.json", dict(version=i))
            (root / "profile-v0.log").write_text("launch", encoding="utf8")
            folder = root / "profile-v0"
            folder.mkdir()
            (folder / "Memory.csv").write_text(
                f"block_id,GM_to_UB_datas(KB)\n0,{volumes.pop(0)}\n", encoding="utf8")
            (folder / "PipeUtilization.csv").write_text(
                "block_id,aiv_mte2_time(us),aiv_vec_time(us)\n0,7,3\n", encoding="utf8")
            (folder / "OpBasicInfo.csv").write_text(
                "Op Name,Block Dim,Task Duration(us)\ntl_softmax_v0_kernel,1,15\n", encoding="utf8")
            data = pipeline.diagnostic(design, root, i)
            save(folder / "diagnosis.json", data)
            return data

        with patch.object(pipeline, "_collect_once", once):
            result = pipeline.collect_profile(self.root, self.design, 0)
        self.assertEqual(volumes, [])
        return result

    def test_one_clean_capture_needs_no_retry(self):
        self.assertIsNone(self.collect([2])["issue"])
        self.assertFalse((self.root / "profile-v0-first").exists())

    def test_both_launches_remain_bound_to_the_measurement(self):
        data = self.collect([16, 2])
        self.assertIsNone(data["issue"])
        self.assertIn("first_attempt", data)
        first = self.root / "profile-v0-first"
        self.assertTrue((first / "profile.log").exists())
        for name, keys, value in (("launch.json", ("version",), 1),
                                  ("Memory.csv", (), b"block_id,GM_to_UB_datas(KB)\n0,20\n")):
            with changed(first / name, *keys, value=value), self.assertRaises(ValueError):
                pipeline.diagnostic(self.design, self.root, 0)

    def test_persistent_anomaly_disables_feedback(self):
        data = self.collect([0, 12])
        self.assertTrue(data["issue"])
        self.assertIsNone(data["experiment"])
        self.assertFalse(expand(self.design, data)[1]["added"])

    def test_missing_vector_work_with_valid_volume_is_suspect(self):
        profile(self.root, self.design, 0)
        with changed(self.root / "profile-v0/PipeUtilization.csv",
                     value=b"block_id,aiv_mte2_time(us),aiv_vec_time(us)\n0,7,0\n"):
            self.assertTrue(pipeline.diagnostic(self.design, self.root, 0)["issue"])
