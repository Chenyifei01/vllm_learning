"""MIX overlap constraints on synthetic counters and known activity timelines."""

import json
import tempfile
import unittest
from fractions import Fraction
from itertools import product
from pathlib import Path

from ascend950_agent.tests.test_tl_mix_profile import _TABLES
from ascend950_agent.tl.overlap import _bounds, analyze


TABLE = _TABLES["PipeUtilization"]


class OverlapTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def read(self, data=TABLE):
        (self.folder / "PipeUtilization_123.csv").write_text(data, encoding="utf-8-sig")
        result = analyze(self.folder, 2)
        json.dumps(result, allow_nan=False)
        return result

    def test_excludes_summary_and_wrong_roles(self):
        result = self.read(TABLE + "Average,,999,999,999,999,999,999,999\n")
        cube, vec = result["aic"], result["aiv"]
        self.assertEqual(cube["rows"], 2)
        self.assertEqual(cube["mean_us"], 24)
        self.assertEqual(cube["tail_ratio"], 1.5)
        self.assertEqual(cube["slowest"], "1/cube0")
        self.assertEqual(cube["pipes"], ["cube", "mte2", "fixpipe"])
        self.assertEqual(cube["pair"], ["cube", "mte2"])
        self.assertEqual(cube["pair_us"], [0, 3])
        self.assertEqual(cube["overlap_us"], [0, 5])
        self.assertEqual(cube["uncovered_us"], [11, 16])
        self.assertEqual(vec["rows"], 4)
        self.assertEqual(vec["tail_ratio"], 1.2)
        self.assertEqual(vec["slowest"], "1/vector0")
        self.assertEqual(vec["pair"], ["vec", "mte3"])
        self.assertEqual(vec["pair_us"], vec["overlap_us"])
        self.assertEqual(vec["uncovered_us"], [3, 5])
        self.assertIn("同步等待", vec["interpretation"])
        header, *rows = TABLE.splitlines()
        self.assertEqual(self.read("\n".join([header, *reversed(rows)])), result)

    def test_bound_each_row_before_averaging(self):
        # First row forces 8 us for the first two pipes and at least 8.5 us
        # for some two or more. Second row permits disjoint activity.
        cube = self.read(TABLE.replace("12,6,4,1", "10,9,9,9"))["aic"]
        self.assertEqual(cube["pair_us"], [4, 5.5])
        self.assertEqual(cube["overlap_us"], [4.25, 7.5])
        self.assertEqual(cube["uncovered_us"], [10.5, 13.5])
        cube = self.read(TABLE.replace("12,6,4,1", "10,9,9,1"))["aic"]
        self.assertEqual(cube["overlap_us"], [4, 7.25])
        self.assertEqual(cube["pair_us"], [4, 5.5])

    def test_whole_optional_column_or_no_column(self):
        header, *rows = TABLE.splitlines()
        data = "\n".join([header + ",aic_mte1_time(us),aic_scalar_time(us)"] +
                         [line + (",0,10" if line.startswith("0,cube0") else ",0,NA") for line in rows])
        cube = self.read(data)["aic"]
        self.assertEqual(cube["pipes"], ["cube", "mte2", "fixpipe", "mte1"])
        self.assertEqual(cube["omitted_pipes"], ["mte3", "scalar"])
        self.assertEqual(cube["overlap_us"], self.read()["aic"]["overlap_us"])
        with self.assertRaises(ValueError):
            self.read(data.replace(",0,10\n", ",0,13\n"))

    def test_invalid_readings_and_coverage(self):
        for change in ("0,1,1,1", "12,0,4,1", "12,-1,4,1", "12,13,4,1", "12,6,4,12.0001",
                       "NaN,6,4,1", "12,inf,4,1", "12,6,NA,1"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read(TABLE.replace("12,6,4,1", change))
        for key in ("aic_time(us)", "aiv_mte3_time(us)", "block_id", "sub_block_id"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.read(TABLE.replace(key, "unknown"))
        for change in ("1,vector0", "2,vector1", "1,vector2", "Average,"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read(TABLE.replace("1,vector1", change))

    def test_requires_one_table_and_positive_block_count(self):
        with self.assertRaises(ValueError):
            analyze(self.folder, 2)
        self.read()
        for blocks in (0, -1, True, 2.0, 1, 3):
            with self.subTest(blocks=blocks), self.assertRaises(ValueError):
                analyze(self.folder, blocks)
        (self.folder / "PipeUtilization.csv").write_text(TABLE, encoding="utf-8")
        with self.assertRaises(ValueError):
            analyze(self.folder, 2)

    def test_finite_results_even_for_large_inputs_and_decimal_boundaries(self):
        self.read(TABLE.replace("12,6,4,1", "1e308,1e308,1e308,1e308"))
        cube = self.read(TABLE.replace("12,6,4,1", "0.6,0.1,0.2,0.3"))["aic"]
        self.assertEqual(cube["overlap_us"][0], 0)

    def test_bounds_contain_every_three_tick_four_pipe_schedule(self):
        intervals = {}
        for ticks in product(range(16), repeat=3):
            # Each tick is a bit mask of the active pipes.
            active = tuple(sum(bool(t & flag) for t in ticks) for flag in (1, 2, 4, 8))
            if active not in intervals:
                intervals[active] = _bounds(Fraction(3), list(map(Fraction, active)))
            observed = (sum(t.bit_count() >= 2 for t in ticks), ticks.count(0),
                        sum(t & 3 == 3 for t in ticks))
            for (lower, upper), value in zip(intervals[active], observed):
                self.assertLessEqual(lower, value)
                self.assertLessEqual(value, upper)
