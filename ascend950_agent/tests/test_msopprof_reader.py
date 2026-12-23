import json
import tempfile
import unittest
from pathlib import Path

from ascend950_agent.msopprof_reader import read_profile


class TestProfile(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, stem, content):
        (self.root / f"{stem}.csv").write_text(content, encoding="utf-8-sig")

    def test_mix_one_launch(self):
        stamp = "_20240603022812284"
        self.write("OpBasicInfo" + stamp,
                   "Op Name,Op Type,Task Duration(us),Block Dim,Mix Block Dim,Device Id,"
                   "Current Freq,Rated Freq,SoC Version,\n"
                   "Example,mix,18.25,1,2,0,1000,1000,Ascend950PR,\n")
        self.write("PipeUtilization" + stamp,
                   "block_id,sub_block_id,aiv_time(us),aiv_vec_ratio,aiv_mte2_ratio,aic_cube_ratio,\n"
                   "0,vector0,16,0.6,0.9,NA,\n"
                   "0,vector1,10,80%,NA,N/A,\n"
                   "0,cube0,NA,NA,NA,0.88,\n"
                   "Average,,15,0.3,0.3,0.3,\n")
        self.write("Memory" + stamp, "block_id,GM_to_UB_datas(KB),read_main_memory_datas(KB)\n0,8,1\n")
        self.write("L2Cache" + stamp, "block_id,aiv_read_hit_rate(%)\n0,0.25\n1,95%\n2,NA\n")
        data = read_profile(self.root)
        self.assertEqual(data["warnings"], [])
        self.assertEqual(data["basic"]["device_id"], "0")
        self.assertEqual(data["basic"]["soc"], "Ascend950PR")
        self.assertEqual(data["basic"]["task_duration_us"], 18.25)
        self.assertEqual(data["pipe"]["aiv_vec_ratio"]["mean"], 0.7)
        self.assertEqual(data["pipe"]["aic_cube_ratio"]["count"], 1)
        self.assertEqual(data["pipe"]["aiv_mte2_ratio"]["mean"], 0.9)
        self.assertEqual(data["memory"]["GM_to_UB_datas(KB)"]["max"], 8)
        self.assertEqual(data["l2"]["aiv_read_hit_rate(%)"]["mean"], 47.625)
        self.assertTrue(data["observations"])
        json.dumps(data, allow_nan=False)

    def test_missing_values_invalid_measurements_and_real_zero(self):
        self.write("OpBasicInfo", "Device ID,Task Duration(us),Current Freq,Rated Freq\n0,N/A,900,1000\n")
        self.write("PipeUtilization", "block_id,aiv_time(us),aiv_vec_ratio,aiv_mte3_ratio\n"
                   "0,5,0,NA\n1,inf,90,NA\n2,-5,N/A,NaN\n")
        data = read_profile(self.root)
        self.assertNotIn("soc", data["basic"])
        self.assertNotIn("task_duration_us", data["basic"])
        self.assertNotIn("aiv_mte3_ratio", data["pipe"])
        self.assertEqual(data["pipe"]["aiv_vec_ratio"]["count"], 1)
        self.assertEqual(data["pipe"]["aiv_vec_ratio"]["mean"], 0)
        self.assertEqual(data["pipe"]["aiv_time(us)"]["min"], 5)
        self.assertTrue(any("频率" in message for message in data["warnings"]))
        json.dumps(data, allow_nan=False)

    def test_no_recursive_mixing(self):
        nested = self.root / "kernel"
        nested.mkdir()
        (nested / "OpBasicInfo.csv").write_text("Task Duration(us)\n7\n")
        data = read_profile(self.root)
        self.assertEqual(data["basic"], {})
        self.assertTrue(data["warnings"])

    def test_duplicate_launch(self):
        self.write("OpBasicInfo", "Task Duration(us)\n1\n2\n")
        with self.assertRaises(ValueError):
            read_profile(self.root)

    def test_duplicate_block(self):
        self.write("PipeUtilization", "block_id,sub_block_id,aiv_vec_ratio\n0,vector0,.5\n0,vector0,.2\n")
        with self.assertRaises(ValueError):
            read_profile(self.root)

    def test_mismatched_timestamps(self):
        self.write("OpBasicInfo_20240603022812284", "Task Duration(us)\n1\n")
        self.write("PipeUtilization_20240603022812285", "block_id,aiv_vec_ratio\n0,.5\n")
        with self.assertRaises(ValueError):
            read_profile(self.root)

    def test_duplicate_files(self):
        self.write("PipeUtilization", "block_id,aiv_vec_ratio\n0,.5\n")
        self.write("PipeUtilization_20240603022812284", "block_id,aiv_vec_ratio\n0,.2\n")
        with self.assertRaises(ValueError):
            read_profile(self.root)
