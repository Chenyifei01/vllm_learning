"""Static Softmax recognition and host-only probability checks."""

import unittest
from pathlib import Path

import numpy as np

from ascend950_agent.judge import read_case
from ascend950_agent.offline.agent import prepare
from ascend950_agent.tl.softmax_contract import match, oracle, properties


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "offline" / "softmax.py"
SOURCE = EXAMPLE.read_text(encoding="utf-8")
DIRECT = "def golden(x): return x.softmax(-1)"


def plan(source=SOURCE, shape=(1001, 4093), dtype="fp32", extra=False):
    spec = read_case(EXAMPLE.with_suffix(".json"))
    spec["inputs"]["x"] = dict(shape=list(shape), dtype=dtype)
    if extra:
        spec["inputs"]["unused"] = spec["inputs"]["x"].copy()
    return prepare(source, spec)


class SoftmaxContractTests(unittest.TestCase):
    def test_same_last_axis_computation(self):
        for source in (SOURCE, DIRECT, "import torch\ndef golden(x): return torch.softmax(x, dim=1)",
                       "def golden(x):\n    y = (x-x.amax(1, True)).exp()\n    return y / y.sum(1, True)",
                       "import numpy as np\ndef golden(x):\n    y = np.exp(x-np.max(x, axis=1, keepdims=True))"
                       "\n    return y / np.sum(y, axis=-1, keepdims=True)"):
            with self.subTest(source=source):
                self.assertEqual(match(plan(source)), (1001, 4093))

    def test_lookalikes_are_rejected_even_on_square_inputs(self):
        near = [DIRECT.replace("-1", "0"), SOURCE.replace("dim=-1", "dim=0", 1),
                SOURCE.replace("sum(dim=-1", "sum(dim=0"), SOURCE.replace("keepdim=True", "keepdim=False"),
                SOURCE.replace("x - top", "top - x"), SOURCE.replace("amax", "mean"),
                SOURCE.replace("sum", "mean"), SOURCE.replace("return e /", "return x /"),
                SOURCE.replace("e.sum", "x.sum"), SOURCE.replace("return e /", "return top, e /"),
                SOURCE.replace("e / e.sum", "e * e.sum"), "def golden(x): return (x+1).softmax(-1)",
                "def golden(x):\n    e=x.exp()\n    return e/e.sum(-1,True)"]
        for source in near:
            with self.subTest(source=source):
                self.assertIsNone(match(plan(source, (16, 16))))

    def test_interface_constraints_and_size_limits(self):
        self.assertIsNone(match(plan("def golden(x, unused): return x.softmax(-1)", extra=True)))
        for changes in (dict(dtype="fp16"), dict(strides=[1, 1001])):
            altered = plan(DIRECT)
            altered["spec"]["inputs"]["x"].update(changes)
            self.assertIsNone(match(altered))
        for shape in ((4093,), (1, 4, 4093), (1, 8193), (2049, 8192)):
            with self.subTest(shape=shape):
                self.assertIsNone(match(plan(DIRECT, shape)))
        for dtype in ("fp16", "bf16"):
            self.assertIsNone(match(plan(DIRECT, dtype=dtype)))
        self.assertEqual(match(plan(DIRECT, (2048, 8192))), (2048, 8192))
        self.assertEqual(match(plan(DIRECT, (1, 1))), (1, 1))

    def test_reference_matches_logsumexp_and_exercises_tails(self):
        rows, cols = 67, 4093
        design = dict(rows=rows, cols=cols, size=rows * cols)
        (x,), expected = oracle(design, 950)
        for a in (x, expected):
            self.assertEqual((a.shape, a.dtype, a.flags.c_contiguous), ((rows * cols,), np.float32, True))
        values = x.reshape(rows, cols).astype(np.float64)
        p = expected.reshape(rows, cols)
        self.assertTrue((values[0] < 0).all())
        self.assertEqual(int(values[0].argmax()), cols - 1)
        np.testing.assert_array_equal(p[1], np.full(cols, 1 / cols, dtype=np.float32))
        self.assertEqual(p[2, -1], 1)
        np.testing.assert_array_equal(p[3, [0, -1]], [0.5, 0.5])
        normalizer = np.logaddexp.reduce(values, axis=1, keepdims=True)
        np.testing.assert_allclose(p, np.exp(values - normalizer), atol=1e-13, rtol=1e-7)
        self.assertTrue(properties(expected, [rows, cols])["passed"])
        np.testing.assert_array_equal(x, oracle(design, 950)[0][0])
        self.assertFalse(np.array_equal(x, oracle(design, 951)[0][0]))

    def test_single_column_and_bad_design(self):
        for rows in (1, 7):
            _, y = oracle(dict(rows=rows, cols=1, size=rows), 123)
            np.testing.assert_array_equal(y, np.ones(rows, dtype=np.float32))
        for rows, cols, size in ((4, 5, 19), (0, 64, 0), (1, 8193, 8193), (2049, 8192, 2049 * 8192)):
            with self.assertRaises(ValueError):
                oracle(dict(rows=rows, cols=cols, size=size), 950)

    def test_check_probability_mass_independently_of_element_tolerance(self):
        values = np.full((67, 4093), 1 / 4093, np.float32)
        values[-1] += 1e-7
        result = properties(values, values.shape)
        self.assertFalse(result["passed"])
        self.assertEqual(result["invalid_rows"], 1)
        self.assertAlmostEqual(result["max_row_error"], 4093e-7, places=6)
        values = np.array([[0.25, 0.75], [-0.5, 1.5], [1, 0], [0, 0]], dtype=np.float32)
        self.assertEqual(properties(values.ravel(), values.shape),
                         dict(passed=False, invalid_rows=2, max_row_error=1.0))
        values[0, 1] = np.nan
        values[2, 0] = np.inf
        self.assertEqual(properties(values, values.shape),
                         dict(passed=False, invalid_rows=4, max_row_error=None))

    def test_check_never_broadcasts_or_reinterprets_invalid_layout(self):
        for a in (np.ones(2), np.ones((2, 2, 1)), np.ones((1, 4)), np.ones((2, 2)).T,
                  np.ones(4, np.int32), np.ones(4, np.complex64)):
            with self.subTest(shape=a.shape), self.assertRaises(ValueError):
                properties(a, [2, 2])
