"""Host-only checks of the restricted single-head attention graph and dataset."""

import hashlib
import unittest
from pathlib import Path

import numpy as np

from ascend950_agent.judge import read_case
from ascend950_agent.offline.agent import prepare
from ascend950_agent.offline.graph import analyze
from ascend950_agent.tl.attention_contract import match, oracle


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "offline" / "attention.py"
SOURCE = EXAMPLE.read_text(encoding="utf-8")
SCALE = 0.08838834764831845


def plan(source=SOURCE, m=128, n=128, depth=128, dtype="fp16", **target):
    spec = read_case(EXAMPLE.with_suffix(".json"))
    for name, rows in (("q", m), ("k", n), ("v", n)):
        spec["inputs"][name] = dict(shape=[rows, depth], dtype=dtype)
    spec["target"].update(target)
    return prepare(source, spec)


class AttentionContractTests(unittest.TestCase):
    def test_example_and_dependencies(self):
        p = prepare(SOURCE, read_case(EXAMPLE.with_suffix(".json")))
        self.assertEqual(match(p), (3584, 512, SCALE))
        self.assertEqual(p["query"]["mode"], "MIX")
        self.assertEqual([x["multiply_accumulates"] for x in p["analysis"]["work"] if x["op"] == "matmul"],
                         [3584 * 128 * 512] * 2)
        self.assertEqual(p["graph"]["tensors"][-1], dict(name="out0", io="write", shape=[3584, 128], dtype="fp32"))
        alternate = """def golden(q, k, v, scale=0.125):
    values = v.float()
    key = k.float().transpose(0, 1)
    logits = torch.matmul(q.float(), key) * scale
    return logits.softmax(1) @ values
"""
        self.assertEqual(match(plan(alternate, 256, 384)), (256, 384, 0.125))

    def test_transpose_is_static_and_rank_two(self):
        inputs = dict(x=dict(shape=[256, 128], dtype="fp16"))
        for args in ("-2, -1", "0, 1"):
            node = analyze(f"def golden(x): return x.transpose({args})", inputs)["nodes"][-1]
            self.assertEqual(node["attrs"], dict(axes=[0, 1]))
            self.assertEqual((node["shape"], node["dtype"]), ([128, 256], "fp16"))
        for expr in ("x.transpose(0)", "x.transpose(0, 0)", "x.transpose(0, 2)", "x.transpose(x, 1)",
                     "x.transpose(0., 1)", "x.transpose(False, True)", "x.transpose(dim0=0, dim1=1)",
                     "np.transpose(x, 0, 1)", "x.transpose_(0, 1)"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                analyze(f"def golden(x): return {expr}", inputs)
        inputs["x"]["shape"].insert(0, 1)
        with self.assertRaises(ValueError):
            analyze("def golden(x): return x.transpose(-2, -1)", inputs)

    def test_transpose_does_not_reuse_legacy_row_tiles_or_alias_outputs(self):
        spec = read_case(EXAMPLE.with_suffix(".json"))
        spec["inputs"] = dict(x=dict(shape=[128, 128], dtype="fp32"))
        for expr in ("x.transpose(0, 1)", "x.transpose(0, 1).softmax(-1)", "x @ x.transpose(0, 1)"):
            with self.subTest(expr=expr):
                p = prepare(f"def golden(x): return {expr}", spec)
                self.assertIn("Transpose", p["analysis"]["tags"])
                self.assertEqual(p["design"]["status"], "NEEDS_DESIGN")
                self.assertFalse(p["design"]["candidates"])
                self.assertFalse(p["design"]["codegen_supported"])
        for expr in ("x.transpose(0, 1), x.transpose(-2, -1)", "y, y.transpose(0, 1).transpose(0, 1)"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                prepare(f"def golden(x):\n    y = x.square()\n    return {expr}", spec)

    def test_square_lookalikes(self):
        for source in (SOURCE.replace("q.float()", "v.float()", 1),
                       SOURCE.replace("q, k, v", "k, q, v"),
                       SOURCE.replace("q, k, v", "q, v, k"),
                       SOURCE.replace(".transpose(-2, -1)", ""),
                       SOURCE.replace("k.float().transpose(-2, -1)", "k.transpose(-2, -1).float()"),
                       SOURCE.replace("dim=-1", "dim=0"),
                       SOURCE.replace("scores *", "scores +"),
                       SOURCE.replace("scores *", "scores /"),
                       SOURCE.replace("@ v.float()", "* v.float()"),
                       SOURCE.replace("@ v.float()", "@ v.float().relu()"),
                       SOURCE.replace("return torch", "return scores, torch")):
            with self.subTest(source=source):
                self.assertIsNone(match(plan(source)))
        for dtype in ("fp32", "bf16"):
            self.assertIsNone(match(plan(dtype=dtype)))
        self.assertIsNone(match(plan(depth=64)))
        p = plan()
        p["spec"]["inputs"]["v"]["strides"] = [1, 128]
        self.assertIsNone(match(p))
        p = plan()
        p["graph"]["nodes"][-1]["dtype"] = "fp16"
        self.assertIsNone(match(p))

    def test_dimensions_scale_and_cores(self):
        for m, n in ((128, 128), (16384, 1024), (4096, 4096)):
            self.assertEqual(match(plan(m=m, n=n)), (m, n, SCALE))
        for m, n in ((64, 128), (128, 129), (16512, 128), (128, 4224), (4224, 4096)):
            with self.subTest(m=m, n=n):
                self.assertIsNone(match(plan(m=m, n=n)))
        for value in ("0.0", "-0.125", "0.1250000001", "0.1", "0.088388"):
            self.assertIsNone(match(plan(SOURCE.replace(str(SCALE), value))))
        self.assertIsNone(match(plan(aiv=55)))
        for key in ("aic", "aiv"):
            p = plan()
            del p["spec"]["target"][key]
            self.assertIsNone(match(p))
        for change in (dict(m=0), dict(m=True), dict(n=-128), dict(n=128.0), dict(m=2**40),
                       dict(scale=float("nan")), dict(scale=float("inf")), dict(scale=0.25),
                       dict(size=128), dict(inputs=[128, 128, 128]), dict(size=16384.0),
                       dict(inputs=[16384.0, 16384, 16384])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                oracle(dict(dict(m=128, n=128, scale=SCALE), **change), 950)
        for seed in (None, True, -1, 2**32):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                oracle(dict(m=128, n=128, scale=SCALE), seed)

    def test_oracle_matches_dense_fp64_softmax_and_has_adversarial_rows(self):
        for m, n, scale in ((128, 128, 0.125), (1152, 256, SCALE), (128, 4096, SCALE)):
            with self.subTest(m=m, n=n, scale=scale):
                inputs, output = oracle(dict(m=m, n=n, scale=scale), 950)
                for a, rows in zip(inputs, (m, n, n)):
                    self.assertEqual((a.shape, a.dtype, a.flags.c_contiguous), ((rows * 128,), np.float16, True))
                    self.assertLessEqual(np.max(np.abs(a)), 0.5)
                    np.testing.assert_array_equal(a * 8, np.rint(a * 8))
                self.assertEqual((output.shape, output.dtype, output.flags.c_contiguous), ((m * 128,), np.float32, True))
                q, k, v = (a.reshape(-1, 128).astype(np.float64) for a in inputs)
                logits = (q @ k.T) * scale
                peaks = logits[0].reshape(-1, 128).max(axis=1)
                self.assertTrue((np.diff(peaks) > 0).all())
                self.assertEqual(logits[0].argmax(), n - 1)
                self.assertEqual(np.ptp(logits[1]), 0)
                np.testing.assert_array_equal(np.flatnonzero(logits[2] == logits[2].max()), [0, n - 2])
                weights = np.exp(logits - logits.max(axis=1, keepdims=True))
                dense = (weights / weights.sum(axis=1, keepdims=True)) @ v
                np.testing.assert_allclose(output, dense.ravel(), rtol=6e-8, atol=1e-15)
                np.testing.assert_array_equal(output.reshape(m, 128)[1], v.mean(axis=0).astype(np.float32))

    def test_replay_fingerprints(self):
        design = dict(m=1152, n=256, scale=SCALE)
        inputs, output = oracle(design, 950)
        digest = hashlib.sha256()
        for a in inputs:
            digest.update(a)
        self.assertEqual(digest.hexdigest(), "bd31373c0d1953d56e0d2b13f537bb11cd788ffd8f2ff49c53edc998fec3cae9")
        self.assertEqual(hashlib.sha256(output).hexdigest(),
                         "1cb44b805fc8eaa0e50f9a39fb132b744871a51f83132e95420586e717e783fd")
        self.assertFalse(np.array_equal(output, oracle(design, 951)[1]))
