"""Host-only checks of MatMul + ReLU graph dependencies and exact reference values."""

import unittest
from pathlib import Path

import numpy as np

from ascend950_agent.judge import read_case
from ascend950_agent.offline.agent import prepare
from ascend950_agent.tl.cv_contract import match, oracle, pre_relu


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "offline" / "matmul_relu.py"
SOURCE = EXAMPLE.read_text(encoding="utf-8")
PRE_EXAMPLE = EXAMPLE.with_name("relu_matmul_relu.py")
PRE_SOURCE = PRE_EXAMPLE.read_text(encoding="utf-8")


def plan(source=SOURCE, dims=(64, 64, 64), dtype="fp16", **target):
    m, k, n = dims
    spec = read_case(EXAMPLE.with_suffix(".json"))
    spec["inputs"] = dict(x=dict(shape=[m, k], dtype=dtype), w=dict(shape=[k, n], dtype=dtype))
    spec["target"].update(target)
    return prepare(source, spec)


class MatmulReluContractTests(unittest.TestCase):
    def test_example_and_equivalent_call_forms(self):
        p = prepare(SOURCE, read_case(EXAMPLE.with_suffix(".json")))
        self.assertEqual(match(p), (1792, 128, 512))
        self.assertFalse(pre_relu(p))
        self.assertEqual(p["query"]["mode"], "MIX")
        self.assertEqual(p["graph"]["tensors"][-1]["dtype"], "fp32")
        self.assertEqual(p["analysis"]["work"][-2]["multiply_accumulates"], 1792 * 128 * 512)
        for src in (SOURCE, "def golden(x, w): return torch.matmul(x.float(), w.float()).relu()",
                    "def golden(x, w):\n    b = w.float()\n    y = x.float().matmul(b)\n    return y.relu()"):
            with self.subTest(src=src):
                self.assertEqual(match(plan(src, (64, 16, 128))), (64, 16, 128))

    def test_pre_relu_only_before_the_left_cast_and_at_k128(self):
        p = prepare(PRE_SOURCE, read_case(PRE_EXAMPLE.with_suffix(".json")))
        self.assertEqual(match(p), (1792, 128, 512))
        self.assertTrue(pre_relu(p))
        dims = (128, 128, 128)
        for src in ("def golden(x, w): return (x.relu().float() @ w.float()).relu()",
                    "def golden(x, w):\n    b = w.float()\n    return torch.matmul(x.relu().float(), b).relu()",
                    "def golden(x, w):\n    a = x.relu()\n    b = w.float()\n    return (a.float() @ b).relu()"):
            with self.subTest(src=src):
                p = plan(src, dims)
                self.assertEqual(match(p), dims)
                self.assertTrue(pre_relu(p))
        for expr in ("x.float().relu() @ w.float()", "x.float() @ w.relu().float()",
                     "w.relu().float() @ x.float()", "x.relu().float() @ w.relu().float()",
                     "x.relu().float() @ x.float()", "x.float() @ w.float()"):
            with self.subTest(expr=expr):
                p = plan(f"def golden(x, w): return ({expr}).relu()", dims)
                self.assertFalse(pre_relu(p))
                if ".relu()" in expr:
                    self.assertIsNone(match(p))
        for k in (16, 64, 112, 144, 256):
            with self.subTest(k=k):
                p = plan(PRE_SOURCE, (64, k, 128))
                self.assertIsNone(match(p))
                self.assertFalse(pre_relu(p))
                with self.assertRaises(ValueError):
                    oracle(dict(m=64, k=k, n=128, pre_relu=True), 950)

    def test_square_matrix_lookalikes(self):
        for expr in ("w.float() @ x.float()", "(x @ w).float()", "x @ w", "x.float() @ x.float()",
                     "x.float() * w.float()", "x.float() @ w.float() + 1", "x.float().relu() @ w.float()"):
            with self.subTest(expr=expr):
                self.assertIsNone(match(plan(f"def golden(x, w): return torch.relu({expr})")))
        self.assertIsNone(match(plan("def golden(x,w): return x.float().relu() @ w.float()")))
        self.assertIsNone(match(plan("def golden(x,w):\n    z = x.float() @ w.float()\n    return z, z.relu()")))
        for dtype in ("fp32", "bf16"):
            self.assertIsNone(match(plan(dtype=dtype)))
        spec = read_case(EXAMPLE.with_suffix(".json"))
        spec["inputs"]["unused"] = spec["inputs"]["w"]
        self.assertIsNone(match(prepare(SOURCE.replace("x, w", "x, w, unused"), spec)))

    def test_relu_is_unary_and_torch_only(self):
        for expr in ("np.relu(x)", "torch.relu(x, w)", "x.relu(inplace=True)", "x.relu_()"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                plan(f"def golden(x, w): return {expr}")

    def test_sizes_and_target_constraints(self):
        for dims in ((64, 16, 64), (2048, 256, 2048), (4096, 64, 4096)):
            self.assertEqual(match(plan(dims=dims)), dims)
        for dims in ((65, 16, 64), (64, 16, 63), (64, 24, 64), (64, 272, 64),
                     (4096, 16, 4160), (2048, 256, 2112)):
            with self.subTest(dims=dims):
                self.assertIsNone(match(plan(dims=dims)))
        spec = read_case(EXAMPLE.with_suffix(".json"))
        spec["inputs"]["x"]["shape"].insert(0, 1)
        self.assertIsNone(match(prepare(SOURCE, spec)))
        for aic in (0, -1, True, 28.0, "28", None):
            with self.subTest(aic=aic), self.assertRaises(ValueError):
                plan(aic=aic)
        self.assertIsNone(match(plan(aiv=55)))
        for key in ("aic", "aiv"):
            p = plan()
            del p["spec"]["target"][key]
            self.assertIsNone(match(p))

    def test_reproducible_reference_matches_integer_dot_products(self):
        for k in (16, 256):
            m, n = 64, 128
            d = dict(m=m, k=k, n=n)
            (x, w), y = oracle(d, 950)
            for a, length, dtype in ((x, m * k, np.float16), (w, k * n, np.float16), (y, m * n, np.float32)):
                self.assertEqual((a.shape, a.dtype, a.flags.c_contiguous), ((length,), dtype, True))
            for a in (x, w):
                self.assertLessEqual(np.max(np.abs(a)), 0.5)
                np.testing.assert_array_equal(a * 128, np.rint(a * 128))
            left = (x.reshape(m, k) * 128).astype(np.int32)
            right = (w.reshape(k, n) * 128).astype(np.int32)
            scores = left @ right
            self.assertEqual(scores[1, 2], -k * 64**2)
            self.assertEqual(scores[1, 3], 0)
            np.testing.assert_array_equal(y, np.maximum(scores, 0).ravel() * 2.0**-14)
            self.assertFalse(np.signbit(y).any())
            self.assertEqual(y.max(), k / 4)
            self.assertEqual(y[-1], 2.0**-14)
            (x2, w2), y2 = oracle(d, 950)
            for a, b in ((x, x2), (w, w2), (y, y2)):
                self.assertEqual(a.tobytes(), b.tobytes())
            self.assertFalse(np.array_equal(y, oracle(d, 951)[1]))

    def test_invalid_oracle_request(self):
        for change in (dict(m=0), dict(n=-64), dict(k=True), dict(k=272), dict(m=2**30),
                       dict(size=64), dict(inputs=[64, 64])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                oracle(dict(dict(m=64, k=16, n=64), **change), 950)

    def test_pre_relu_preserves_signed_inputs_and_changes_the_reference(self):
        d = dict(m=64, k=128, n=192)
        (x, w), y = oracle(dict(d, pre_relu=True), 950)
        (raw, weights), plain = oracle(d, 950)
        np.testing.assert_array_equal(x, raw)
        np.testing.assert_array_equal(w, weights)
        expected = np.maximum(x.reshape(64, 128).astype(np.float64), 0) @ w.reshape(128, 192)
        np.testing.assert_array_equal(y, np.maximum(expected, 0).ravel())
        self.assertFalse(np.signbit(y).any())
        self.assertEqual(plain.reshape(64, 192)[2, 2], 32.0)
        self.assertEqual(y.reshape(64, 192)[2, 2], 0.0)
