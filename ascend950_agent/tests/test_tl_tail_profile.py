"""Uneven FlashAttention work groups and per-AIC transfer checks."""
import tempfile
import unittest
from pathlib import Path

from ascend950_agent.tests.test_tl_cv_replay import profile
from ascend950_agent.tl.mix_profile import observe_mix


class TailProfileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def capture(self, loads, *, paired=(), edits=None, columns=True):
        # One query tile reads 32 KiB Q and 256 KiB K/V at N=512.
        self.blocks = len(loads)
        self.tiles = sum(loads)
        self.planned = self.tiles * 288 * 1024
        profile(self.root, dict(blocks=self.blocks, gm_to_l1_bytes=self.planned, gm_to_ub_bytes=0,
                                ub_to_gm_bytes=self.tiles * 65536, symbol="tl_attention_v0"))
        path = self.root / "Memory.csv"
        lines = ["block_id,sub_block_id,GM_to_L1_datas(KB),L0C_to_GM_datas(KB)"]
        if columns:
            lines[0] += ",read_main_memory_datas(KB),write_main_memory_datas(KB)"
        for block, count in reversed(list(enumerate(loads))):
            write = 0.125 if block in paired else 0
            read = count * 288 + 0.25 + write
            row = (edits or {}).get(block, (read, write, read, write))
            lines.append(f"{block},cube0," + ",".join(map(str, row if columns else row[:2])))
            lines.extend(f"{block},vector{i}," + ("NA,NA,NA,NA" if columns else "NA,NA") for i in (0, 1))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def observe(self):
        return observe_mix(self.root, self.blocks, self.planned, attention=True, query_tiles=self.tiles)

    def assert_blocked(self, result):
        self.assertTrue(result["issue"])
        self.assertIsNone(result["experiment"])
        self.assertNotIn("residual_blocks", result["metrics"])

    def test_last_partial_wave_uses_high_ids_and_honours_multiple_full_waves(self):
        for loads in ([1] * 27 + [2], [1] * 25 + [2] * 3, [2] * 23 + [3] * 5):
            with self.subTest(tiles=sum(loads)):
                self.capture(loads, paired=range(6))
                report = self.observe()
                self.assertIsNone(report["issue"])
                self.assertEqual(report["metrics"]["query_tiles_by_block"], loads)
                self.assertEqual(report["metrics"]["residual_blocks"], list(range(6)))
                self.assertEqual(report["metrics"]["l0c_to_gm_kb"], 0.75)
                self.assertEqual(report["metrics"]["gm_to_l1_kb"], self.planned / 1024 + 7.75)

    def test_global_sum_cannot_hide_swapped_missing_or_excess_work(self):
        self.capture([2] + [1] * 27)
        legacy = observe_mix(self.root, self.blocks, self.planned, attention=True)
        self.assertIsNone(legacy["issue"])
        self.assertNotIn("query_tiles_by_block", legacy["metrics"])
        self.assert_blocked(self.observe())
        for kb in (0, 288, 575.875, 587.625, 864):
            with self.subTest(kb=kb):
                self.capture([1] * 27 + [2], edits={27: (kb, 0, kb, 0)})
                self.assert_blocked(self.observe())
        self.capture([1] * 27 + [2], edits={27: (576, 0, 576, 0)}, columns=False)
        self.assertIsNone(self.observe()["issue"])

    def test_each_load_class_needs_its_own_control_for_residuals(self):
        self.capture([1, 1, 2, 2], paired=[0, 2])
        result = self.observe()
        self.assertIsNone(result["issue"])
        self.assertEqual(result["metrics"]["residual_blocks"], [0, 2])
        for loads, paired in (([1, 1, 2], [2]), ([1, 1, 2, 2], [0, 2, 3]), ([1, 1, 2, 2], [0, 1, 2])):
            self.capture(loads, paired=paired)
            self.assert_blocked(self.observe())

    def test_unpaired_or_oversized_write_in_either_group_blocks_all_advice(self):
        for row in ((576.25, 0.125, 576.25, 0.125), (576.5, 0.25, 576.5, 0.25),
                    (576.375, 0.125, 576.25, 0.125), (576.25, 0, 576.25, 0.125)):
            with self.subTest(row=row):
                self.capture([1, 1, 2, 2], paired=[0], edits={2: row})
                self.assert_blocked(self.observe())
        self.capture([1, 1, 2, 2], paired=[0], columns=False)
        self.assert_blocked(self.observe())

    def test_invalid_partition_parameters(self):
        self.capture([1, 1, 2])
        for count in (False, 0, 1, 2, -1, 4.0, "4"):
            with self.subTest(count=count):
                self.assert_blocked(observe_mix(self.root, 3, self.planned, attention=True, query_tiles=count))
        self.assert_blocked(observe_mix(self.root, 3, self.planned, query_tiles=4))
        self.assert_blocked(observe_mix(self.root, 3, self.planned + 1, attention=True, query_tiles=4))

    def test_distinct_256_byte_pair_only_on_uneven_loads_with_clean_peer(self):
        self.capture([1, 1, 2], edits={0: (288.5, 0.25, 288.5, 0.25)})
        result = self.observe()
        self.assertIsNone(result["issue"])
        self.assertEqual(result["metrics"]["residual_bytes_per_block"], 256)
        self.assertTrue(any("256 B" in warning for warning in result["warnings"]))
        for loads, delta in (([1, 1, 1], 0.25), ([1, 1, 2], 0.375), ([1, 1, 2], 0.5)):
            row = (288.25 + delta, delta) * 2
            self.capture(loads, edits={0: row})
            self.assert_blocked(self.observe())
