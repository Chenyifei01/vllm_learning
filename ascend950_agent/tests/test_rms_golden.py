"""Host-side precision checks for the fixed-width RMSNorm experiment."""

import json
import math
import unittest

import numpy as np

from ascend950_agent.evaluator import traffic
from ascend950_agent.rmsnorm.golden import (
    ATOL, COLS, MAX_ROWS, RTOL, compare, contract, generate, golden,
)


class RmsGoldenTests(unittest.TestCase):
    def test_contract_counts_broadcast_once(self):
        for rows in (1, 57, MAX_ROWS):
            spec = contract(rows)
            io = traffic(spec["tensors"])
            self.assertEqual(io["logical_bytes"], spec["logical_bytes"])
            self.assertEqual(io["read"], 4 * 4096 * (rows + 1))
            self.assertEqual(io["write"], 4 * 4096 * rows)
            self.assertEqual(spec["work"]["sum_add"], rows * 4095)
            self.assertEqual(spec["epsilon"], 1e-6)
            json.dumps(spec, allow_nan=False)
        for value in (True, 0, -1, 8193, 1.0, "10"):
            with self.subTest(rows=value), self.assertRaises(ValueError):
                generate(value, 0)
            with self.subTest(rows=value), self.assertRaises(ValueError):
                contract(value)
        for value in (False, -1, 1.2, "0"):
            with self.subTest(seed=value), self.assertRaises(ValueError):
                generate(1, value)

    def test_seed_and_edge_rows(self):
        x, gamma = generate(7, 17)
        for a, b, c in zip((x, gamma), generate(7, 17), generate(7, 18)):
            self.assertEqual(a.dtype, np.float32)
            self.assertTrue(a.flags.c_contiguous)
            np.testing.assert_array_equal(a, b)
            self.assertFalse(np.array_equal(a, c))
        self.assertEqual(x.shape, (7, 4096))
        self.assertEqual(gamma.shape, (4096,))
        self.assertLess(gamma.min(), 0)
        self.assertGreater(gamma.max(), 0)
        self.assertGreater(x[0].std(), 0.5)
        self.assertFalse(x[1].any())
        self.assertTrue(0 < np.max(np.abs(x[2])) < 1e-6)
        self.assertEqual(np.count_nonzero(x[3]), 2)
        np.testing.assert_array_equal(x[4, ::2], -x[4, 1::2])
        self.assertTrue(5e-4 < x[5].std() < 2e-3)

    def test_fp64_oracle_matches_scalar_and_keeps_inputs(self):
        x, gamma = generate(65, 9)
        x0, g0 = x.copy(), gamma.copy()
        ref = golden(x, gamma)
        self.assertEqual(ref.dtype, np.float64)
        for i in (0, 1, 2, 3, 4, 5, 64):
            scale = math.sqrt(math.fsum(float(v)**2 for v in x[i]) / 4096 + 1e-6)
            for j in (0, 11, 4095):
                expected = float(x[i, j]) * float(gamma[j]) / scale
                self.assertTrue(math.isclose(ref[i, j], expected, rel_tol=1e-14))
        np.testing.assert_array_equal(x, x0)
        np.testing.assert_array_equal(gamma, g0)
        self.assertTrue(compare(ref.astype(np.float32), ref)["passed"])

    def test_invalid_inputs(self):
        x, g = generate(2, 123)
        for a, b in ((x.ravel(), g), (x[:, :-1], g), (x[::-1], g), (x.astype(float), g),
                     (x[:0], g), (x, g[None]), (x, g[::-1]), (x, g.astype(float)),
                     (x, np.full_like(g, np.inf)), (np.full_like(x, np.nan), g)):
            with self.assertRaises(ValueError):
                golden(a, b)

    def test_output_contract_rejects_broadcast_and_layout(self):
        x, g = generate(2, 3)
        ref = golden(x, g)
        for actual in (ref, x.ravel(), x[:1], x[:, ::-1], x.astype(np.float16), None):
            result = compare(actual, ref)
            self.assertFalse(result["passed"])
            self.assertEqual(result["checked"], 0)
            self.assertIn("reason", result)
        for invalid in (ref[:0], ref.T, ref.astype(np.int32), None):
            self.assertFalse(compare(x, invalid)["passed"])

    def test_finite_tolerance_and_zero_reference(self):
        ref = np.ones((1, COLS), np.float64)
        ref[0, 0] = 0
        actual = ref.astype(np.float32)
        actual[0, 0] = 0.5 * ATOL
        actual[0, 1] += 0.5 * (ATOL + RTOL)
        result = compare(actual, ref)
        self.assertTrue(result["passed"])
        self.assertIsNone(result["max_rel"])
        self.assertEqual(result["nonzero_over_zero"], 1)
        actual[0, 0] = 2 * ATOL
        actual[0, 1] += 2 * (ATOL + RTOL)
        self.assertEqual(compare(actual, ref)["mismatches"], 2)

    def test_nonfinite_values_fail_even_when_equal(self):
        ref = np.ones((1, COLS), np.float64)
        actual = ref.astype(np.float32)
        actual[0, :3] = [np.nan, np.inf, -np.inf]
        ref[0, 1:4] = [np.inf, -np.inf, np.nan]
        result = compare(actual, ref)
        self.assertFalse(result["passed"])
        self.assertEqual(result["nonfinite"], 4)
        self.assertEqual(result["mismatches"], 4)
        json.dumps(result, allow_nan=False)
        actual.fill(np.nan)
        result = compare(actual, ref)
        self.assertIsNone(result["max_abs"])
        self.assertIsNone(result["max_rel"])
        self.assertEqual(result["mismatches"], COLS)

    def test_check_every_element_including_final_chunk(self):
        x, gamma = generate(129, 12)
        ref = golden(x, gamma)
        actual = ref.astype(np.float32)
        actual[-1, -1] = 20
        result = compare(actual, ref)
        self.assertFalse(result["passed"])
        self.assertEqual(result["checked"], actual.size)
        self.assertEqual(result["mismatches"], 1)
        self.assertEqual(result["failures"][0]["index"], [128, 4095])
        self.assertAlmostEqual(result["max_abs"], abs(20 - ref[-1, -1]))
        self.assertAlmostEqual(result["max_rel"], result["max_abs"] / abs(ref[-1, -1]))
        actual[0, :100] += 1
        result = compare(actual, ref)
        self.assertEqual(result["mismatches"], 101)
        self.assertEqual(len(result["failures"]), 5)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
