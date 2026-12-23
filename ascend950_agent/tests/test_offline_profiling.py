"""Coverage and units of the offline msOpProf diagnostics."""

import json
import tempfile
import unittest
from pathlib import Path

from ascend950_agent.offline.profiling import compare_profiles, observe


class TestOfflineProfiling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def profile(self, name="one", blocks=2, soc="Ascend950DT"):
        p = self.root / name
        p.mkdir()
        (p / "OpBasicInfo.csv").write_text(
            "Op Name,Block Dim,SoC,Task Duration(us)\n"
            f"test,{blocks},{soc},20\n")
        (p / "Memory.csv").write_text("block_id,read_main_memory_datas(KB),write_main_memory_datas(KB)\n"
                                      "0,2,0\n1,8,0\nAverage,5,0\n")
        (p / "PipeUtilization.csv").write_text("block_id,aiv_time(us),aiv_vec_time(us),aiv_mte2_time(us),"
                                               "aiv_mte2_ratio\n0,12,3,4,50%\n1,10,2,5,0.6\n")
        (p / "L2Cache.csv").write_text("block_id,aiv_read_hit_rate(%)\n0,15\n1,25\n")
        return p

    def test_times_ratios_imbalance_and_totals(self):
        data = observe(self.profile())
        self.assertTrue(data["diagnostic_only"])
        md = data["metrics"]
        self.assertEqual(md["aiv_mte2_mean_us"], 4.5)
        self.assertAlmostEqual(md["aiv_mte2_ratio"], 0.55)
        self.assertEqual(md["aiv_mte2_max_us"], 5)
        self.assertEqual(md["aiv_read_hit_rate_pct"], 20)
        self.assertAlmostEqual(md["aiv_max_over_mean"], 12 / 11)
        self.assertEqual(md["read_main_memory_kb"], 10)
        self.assertEqual(md["write_main_memory_kb"], 0)
        self.assertEqual(data["experiment"]["direction"], "pipeline")
        self.assertNotIn("search_action", data)
        json.dumps(data, allow_nan=False)

    def test_partial_fields_are_not_zero_and_not_compared(self):
        a, b = self.profile(), self.profile("two")
        (b / "Memory.csv").write_text("block_id,read_main_memory_datas(KB)\n0,1\n1,NA\n")
        (b / "PipeUtilization.csv").write_text("block_id,aiv_time(us),aiv_mte2_time(us)\n"
                                              "0,12,4\n1,5,inf\n")
        result = compare_profiles(a, b)
        obs = result["right"]
        for k in ("read_main_memory_kb", "aiv_mte2_mean_us", "aiv_mte2_ratio", "write_main_memory_kb"):
            self.assertNotIn(k, obs["metrics"])
            self.assertNotIn(k, result["delta"])
        self.assertTrue(any("1/2" in s for s in obs["warnings"]))
        self.assertAlmostEqual(result["delta"]["aiv_mean_us"], -2.5)
        self.assertEqual(result["experiment"]["direction"], "tiling")

    def test_mixed_or_unknown_coverage(self):
        for blocks in ("NA", 0, 3):
            result = observe(self.profile(str(blocks), blocks))
            self.assertEqual(result["metrics"], {"task_duration_us": 20})
            self.assertEqual(result["experiment"]["direction"], "unknown")
        p = self.profile()
        (p / "Memory.csv").write_text("block_id,sub_block_id,read_main_memory_datas(KB)\n0,v0,1\n0,v1,1\n")
        self.assertNotIn("read_main_memory_kb", observe(p)["metrics"])
        (p / "OpBasicInfo.csv").write_text("Block Dim,Mix Block Dim\n2,1\n")
        self.assertEqual(observe(p)["metrics"], {})

    def test_incompatible_devices_do_not_generate_deltas(self):
        result = compare_profiles(self.profile(), self.profile("other", soc="Ascend950PR"))
        self.assertEqual(result["delta"], {})
        self.assertTrue(any("soc" in warning for warning in result["warnings"]))

    def test_historical_logprobs(self):
        data = Path(__file__).resolve().parents[2] / "1216didi_tilelang_training/assets/data"
        samples = [list(data.glob(f"prompt_logprobs_{kind}_trace/OPPROF*")) for kind in ("pure_simd", "hybrid")]
        if not all(len(paths) == 1 for paths in samples):
            self.skipTest("需要仓库内两个历史采集目录")
        result = compare_profiles(samples[0][0], samples[1][0])
        self.assertTrue(result["diagnostic_only"])
        self.assertAlmostEqual(result["left"]["metrics"]["read_main_memory_kb"], 131345.5, places=1)
        self.assertAlmostEqual(result["right"]["metrics"]["read_main_memory_kb"], 66293.0, places=1)
        self.assertLess(result["delta"]["aiv_mte2_mean_us"], -29)
        self.assertLess(abs(result["delta"]["aiv_mte2_ratio"]), 0.01)
        self.assertTrue(any("AIV_MTE2" in note and "百分点" in note for note in result["observations"]))
        self.assertIn("falsifier", result["experiment"])
