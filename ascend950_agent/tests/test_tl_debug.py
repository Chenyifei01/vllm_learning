"""Synthetic logs and host buffers for the offline TileLang diagnostics."""

import json
import unittest

import numpy as np

from ascend950_agent.tl.debug import diagnose, mismatch


class DiagnosisTests(unittest.TestCase):
    def test_compiler_failures(self):
        cases = [
            ("ModuleNotFoundError: No module named 'tilelang'", "DEPENDENCY", "check_environment"),
            ("FileNotFoundError: No such file or directory: 'ptoas'", "DEPENDENCY", "check_environment"),
            ("unsupported target 'abc'", "BACKEND", "check_environment"),
            ("TVMError: UB allocation exceeds limit in T.Pipelined", "UB_CAPACITY", "skip_candidate"),
            ("TVMError: software_pipeline_stage mismatch", "PIPELINE", "skip_candidate"),
            ("AttributeError: module has no attribute foo", "TILELANG_API", "stop"),
            ("TVMError: ptoas failed to assemble instruction", "PTO_ASSEMBLY", "skip_candidate"),
            ("tvm.error.DiagnosticError: wrong index type", "TIR_LOWERING", "skip_candidate"),
        ]
        for log, code, action in cases:
            with self.subTest(code=code):
                result = diagnose("compile", log)
                self.assertEqual((result["code"], result["action"]), (code, action))
                self.assertTrue(result["checks"])

    def test_device_faults_take_priority_over_follow_up_failures(self):
        cases = [
            ("[ASSERT] device index overflow\nNPU function error: 507035", "DEVICE_ASSERT", "stop"),
            ("aclrtSetDevice(0) failed, ACL code 507033", "DEVICE_SETUP", "check_environment"),
            ("NPU out of memory\nPTA call acl api failed", "DEVICE_MEMORY", "stop"),
            ("npuSynchronizeDevice: NPU function error 507035", "DEVICE_RUNTIME", "stop"),
        ]
        for log, code, action in cases:
            with self.subTest(code=code):
                result = diagnose("profile", log + "\nmsopprof exited")
                self.assertEqual((result["code"], result["action"]), (code, action))

    def test_diagnostics_are_closed_and_independent(self):
        sample = "unique-private-marker"
        for stage, log, code in (
            ("precision", "mismatches=42", "PRECISION"),
            ("profile", "", "PROFILE"),
            ("holdout", "基线首尾两段发生漂移", "TIMING_DRIFT"),
            (sample, "", "UNKNOWN"),
        ):
            with self.subTest(stage=stage):
                original = diagnose(stage, log)
                tagged = diagnose(stage, log + "\n/" + sample)
                self.assertEqual(original["code"], code)
                self.assertEqual(original, tagged)
                self.assertNotIn(sample, json.dumps(tagged))
                tagged["checks"].clear()
                self.assertEqual(original, diagnose(stage, log))
        self.assertEqual(diagnose("unknown", "")["action"], "stop")


class MismatchTests(unittest.TestCase):
    def test_inclusive_threshold_and_first_coordinate(self):
        ref = np.array([0, 2, -2, 0, 1, -1], np.float64)
        data = np.array([0, 2.75, -2.75, 0, 1, -1], np.float32)
        check = mismatch(data, ref, .25, .25, [2, 3])
        self.assertTrue(check["passed"])
        self.assertIsNone(check["first"])
        self.assertEqual((check["max_abs"], check["max_rel"]), (.75, .375))
        data[3:] += 1
        check = mismatch(data, ref, .25, .25, (2, 3))
        self.assertFalse(check["passed"])
        self.assertEqual(check["mismatches"], 3)
        self.assertEqual(check["first"], [1, 0])
        self.assertEqual(check["nonzero_over_zero"], 1)
        self.assertIsNone(check["max_rel"])
        json.dumps(check, allow_nan=False)

    def test_reference_nonfinite_and_overflow(self):
        for data, ref, count in (
            ([1, np.inf, -np.inf, np.nan], [1, np.inf, -np.inf, np.nan], 3),
            ([1, 1, 1, 1], [1, np.nan, 1, 1], 1),
            ([1, np.inf, 1, 1], [1, 1, 1, 1], 1),
            ([1, 1e308, 1, 1], [1, -1e308, 1, 1], 0),
        ):
            result = mismatch(np.array(data, float), np.array(ref, float), 0, 0, [2, 2])
            self.assertFalse(result["passed"])
            self.assertEqual(result["nonfinite"], count)
            self.assertEqual(result["mismatches"], count or 1)
            self.assertEqual(result["first"], [0, 1])
            json.dumps(result, allow_nan=False)
        all_nan = np.full(3, np.nan)
        result = mismatch(all_nan, all_nan, 0, 0, [3])
        self.assertEqual(result["mismatches"], 3)
        self.assertIsNone(result["max_abs"])
        self.assertIsNone(result["max_rel"])

    def test_last_chunk_all_elements_and_no_mutation(self):
        shape = (3, 257, 1024)
        ref = np.ones(np.prod(shape), np.float32)
        data = ref.copy()
        data[-2:] = [2, -3]
        data.setflags(write=False)
        ref.setflags(write=False)
        check = mismatch(data, ref, 1e-6, 1e-5, shape)
        self.assertEqual(check["first"], [2, 256, 1022])
        self.assertEqual(check["checked"], ref.size)
        self.assertEqual(check["mismatches"], 2)
        self.assertEqual((check["max_abs"], check["max_rel"]), (4, 4))

    def test_no_broadcast_or_unchecked_tolerance(self):
        x = np.ones(6, np.float32)
        for shape in ([], [2, 1], [-1, -6], [0, 6], [6, True], [6.0], 6, "6"):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                mismatch(x, x, 0, 0, shape)
        for wrong in (x[:1], x.reshape(2, 3), x[::-1], x.astype(complex), x.astype(int), None):
            for a, e in ((wrong, x), (x, wrong)):
                with self.assertRaises(ValueError):
                    mismatch(a, e, 0, 0, (6,))
        for tol in (-1, False, None, np.nan, np.inf, "1.0"):
            for a, r in ((tol, 0), (0, tol)):
                with self.assertRaises(ValueError):
                    mismatch(x, x, a, r, (6,))
