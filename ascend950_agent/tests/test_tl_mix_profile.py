"""Synthetic MIX launch with deliberate counter values on the wrong role."""

import json
import tempfile
import unittest
from pathlib import Path

from ascend950_agent.tl.mix_profile import observe_mix


_TABLES = {
    "OpBasicInfo": "Op Name,Op Type,Task Duration(us),Block Dim,Mix Block Dim,SoC\n"
                   "tl_cv_v0_kernel,MIX,41,2,4,Ascend950DT\n",
    "Memory": "block_id,sub_block_id,GM_to_L1_datas(KB),L0C_to_GM_datas(KB),"
              "L0C_to_L1_datas(KB),GM_to_UB_datas(KB),UB_to_GM_datas(KB)\n"
              "0,cube0,6,0,3,999,999\n0,vector0,999,999,999,1,NA\n0,vector1,NA,NA,NA,2,NA\n"
              "1,cube0,10,0,4,NA,NA\n1,vector0,NA,NA,NA,3,NA\n1,vector1,NA,NA,NA,4,NA\n"
              "Average,,999,999,999,999,999\n",
    "PipeUtilization": "block_id,sub_block_id,aic_time(us),aic_cube_time(us),aic_mte2_time(us),"
                       "aic_fixpipe_time(us),aiv_time(us),aiv_vec_time(us),aiv_mte3_time(us)\n"
                       "0,cube0,12,6,4,1,999,999,999\n0,vector0,999,999,999,999,8,4,1\n"
                       "0,vector1,NA,NA,NA,NA,8,5,3\n1,vector1,NA,NA,NA,NA,12,6,1\n"
                       "1,cube0,36,10,2,3,NA,NA,NA\n1,vector0,NA,NA,NA,NA,12,5,3\n",
    "L2Cache": "block_id,sub_block_id,aic_read_hit_rate(%),aiv_read_hit_rate(%)\n"
               "1,cube0,10%,99\n0,cube0,20,99\n0,vector0,99,20\n0,vector1,99,40\n"
               "1,vector1,99,60\n1,vector0,99,80\n",
}


class MixProfileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name, text in _TABLES.items():
            self.write(name, text)

    def write(self, name, text):
        # Exercise the profiler's optional timestamp, BOM and blank columns.
        data = "".join(f",{line},\n" for line in text.splitlines())
        (self.root / f"{name}_123.csv").write_text(data, encoding="utf-8-sig")

    def read(self, planned=16384):
        result = observe_mix(self.root, 2, planned)
        json.dumps(result, allow_nan=False)
        return result

    def test_role_specific_totals_and_absolute_times(self):
        result = self.read()
        self.assertIsNone(result["issue"])
        self.assertTrue(result["diagnostic_only"])
        self.assertNotIn("csv", result)
        metrics = result["metrics"]
        for key, value in {
            "task_duration_us": 41, "gm_to_l1_kb": 16, "l0c_to_gm_kb": 0,
            "l0c_to_l1_kb": 7, "gm_to_ub_kb": 10, "aic_cube_mean_us": 8,
            "aic_mte2_mean_us": 3, "aic_fixpipe_mean_us": 2, "aiv_vec_mean_us": 5,
            "aiv_mte3_mean_us": 2, "aic_max_over_mean": 1.5, "aiv_max_over_mean": 1.2,
            "aic_read_hit_rate_pct": 15, "aiv_read_hit_rate_pct": 50,
        }.items():
            self.assertEqual(metrics[key], value, key)
        self.assertNotIn("ub_to_gm_kb", metrics)
        self.assertEqual(result["experiment"]["basis"], "aic_cube_mean_us")
        self.assertIn("无法证明", result["interpretation"])

    def test_longest_mean_pipe_selects_a_single_experiment(self):
        for row, basis, direction in (
            ("36,10,34,3", "aic_mte2_mean_us", "pipeline"),
            ("36,10,2,3", "aic_cube_mean_us", "tiling"),
        ):
            self.write("PipeUtilization", _TABLES["PipeUtilization"].replace("36,10,2,3", row))
            hint = self.read()["experiment"]
            self.assertEqual((hint["basis"], hint["direction"]), (basis, direction))

    def test_optional_memory_fields_and_explicit_zero(self):
        self.write("Memory", "block_id,sub_block_id,GM_to_L1_datas(KB),L0C_to_GM_datas(KB),UB_to_GM_datas(KB)\n"
                   "0,cube0,8,0,NA\n1,cube0,8,0,NA\n0,vector0,NA,NA,0\n0,vector1,NA,NA,0\n"
                   "1,vector0,NA,NA,0\n1,vector1,NA,NA,0\n")
        result = self.read()
        self.assertIsNone(result["issue"])
        self.assertEqual(result["metrics"]["ub_to_gm_kb"], 0)
        self.assertNotIn("gm_to_ub_kb", result["metrics"])
        self.assertNotIn("l0c_to_l1_kb", result["metrics"])

    def assert_blocked(self, result):
        self.assertTrue(result["issue"])
        self.assertIn(result["issue"], result["warnings"])
        self.assertIsNone(result["experiment"])

    def test_coverage_requires_all_three_roles_in_every_table(self):
        for name in ("Memory", "PipeUtilization", "L2Cache"):
            for replacement in ("1,cube0", "1,vector2", "2,vector1", "0,vector1", "Average,"):
                with self.subTest(table=name, replacement=replacement):
                    self.write(name, _TABLES[name].replace("1,vector1", replacement))
                    self.assert_blocked(self.read())
            self.write(name, _TABLES[name])
        (self.root / "L2Cache_123.csv").unlink()
        self.assert_blocked(self.read())

    def test_bad_launch_or_counters_block_advice(self):
        for name, old, new in (
            ("OpBasicInfo", "MIX", "vector"), ("OpBasicInfo", "2,4", "1,4"),
            ("OpBasicInfo", "2,4", "2,2"), ("OpBasicInfo", "41", "NA"),
            ("Memory", "6,0,3", "6,0.1,3"), ("Memory", "6,0,3", "6,N/A,3"),
            ("Memory", "6,0,3", "NA,0,3"), ("Memory", "6,0,3", "inf,0,3"),
            ("Memory", "6,0,3", "0,0,3"),
            ("Memory", "6,0,3", "-1,0,3"), ("Memory", "1,NA\n", "1,4\n"),
            ("PipeUtilization", "12,6,4,1", "12,0,4,1"),
            ("PipeUtilization", "12,6,4,1", "12,6,4,NA"),
            ("PipeUtilization", "8,4,1", "8,4,0"),
            ("PipeUtilization", "8,4,1", "8,NaN,1"),
        ):
            with self.subTest(table=name, old=old, new=new):
                self.write(name, _TABLES[name].replace(old, new))
                self.assert_blocked(self.read())
                self.write(name, _TABLES[name])

    def test_transfer_bounds_are_inclusive_and_in_bytes(self):
        for planned in (8192, 32768):
            self.assertIsNone(self.read(planned)["issue"])
        for planned in (8191, 32769, 0, -1):
            self.assert_blocked(self.read(planned))
