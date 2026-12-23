"""Check graph semantics without importing torch, NumPy or the submitted Python."""

import json
import tempfile
import unittest
from pathlib import Path

from ascend950_agent.evaluator import traffic
from ascend950_agent.offline.graph import analyze


def tensor(*shape, dtype="fp32"):
    return dict(shape=list(shape), dtype=dtype)


X = {"x": tensor(32, 4096)}


class GoldenGraphTests(unittest.TestCase):
    def test_rmsnorm(self):
        src = """import torch
def golden(x: torch.Tensor, gamma, eps: float = 1e-6):
    z = x.float()
    scale = torch.rsqrt((z * z).mean(dim=-1, keepdim=True) + eps)
    return z * scale * gamma
"""
        g = analyze(src, dict(x=tensor(32, 4096, dtype="bf16"), gamma=tensor(4096)))
        self.assertEqual(json.loads(json.dumps(g, allow_nan=False)), g)
        nodes = {n["id"]: n for n in g["nodes"]}
        self.assertEqual(next(n for n in nodes.values() if n["op"] == "const")["attrs"]["value"], 1e-6)
        m = next(n for n in nodes.values() if n["op"] == "mean")
        self.assertEqual(m["shape"], [32, 1])
        self.assertEqual(m["attrs"], {"axes": [1], "keepdim": True})
        square = nodes[m["args"][0]]
        self.assertEqual(square["args"][0], square["args"][1])
        self.assertEqual(nodes[square["args"][0]]["op"], "cast")
        self.assertEqual(nodes[g["outputs"][0]]["dtype"], "fp32")
        self.assertEqual(traffic(g["tensors"])["logical_bytes"], 32 * 4096 * 6 + 4096 * 4)

    def test_stable_softmax_numpy(self):
        g = analyze("""import numpy as np
def fn(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
""", X, function="fn")
        self.assertEqual([n["op"] for n in g["nodes"]], ["input", "amax", "sub", "exp", "sum", "div"])
        self.assertEqual([t["shape"] for t in g["tensors"]], [[32, 4096], [32, 4096]])

    def test_torch_softmax_and_reductions(self):
        g = analyze("def golden(x): return torch.softmax(x, dim=-1), x.amax((0, -1)), x.sum(1, True)", X)
        self.assertEqual(g["nodes"][1]["attrs"]["axes"], [1])
        self.assertEqual([t["shape"] for t in g["tensors"][1:]], [[32, 4096], [], [32, 1]])
        self.assertEqual(traffic(g["tensors"])["write"], 4 * (32 * 4096 + 1 + 32))

    def test_sinh(self):
        for expr in ("torch.sinh(x)", "np.sinh(x)", "x.sinh()"):
            g = analyze(f"def golden(x): return {expr}", {"x": tensor(1024, dtype="fp16")})
            self.assertEqual([n["op"] for n in g["nodes"]], ["input", "sinh"])
            self.assertEqual(g["tensors"][1]["dtype"], "fp16")
            self.assertEqual(traffic(g["tensors"])["logical_bytes"], 4096)

    def test_broadcast_batched_matmul(self):
        g = analyze("def golden(x, w, b): return x @ w + b",
                    dict(x=tensor(5, 8, 16), w=tensor(1, 16, 7), b=tensor(7)))
        self.assertEqual(g["nodes"][-2]["op"], "matmul")
        self.assertEqual(g["tensors"][-1]["shape"], [5, 8, 7])
        for w in (tensor(2, 16, 7), tensor(17, 7), tensor(16, 7, dtype="fp16"), tensor(16)):
            with self.assertRaises(ValueError):
                analyze("def golden(x, w): return torch.matmul(x, w)", dict(x=tensor(5, 8, 16), w=w))
        with self.assertRaises(ValueError):
            analyze("def golden(x, y): return x + y", dict(x=tensor(4, 3), y=tensor(4)))

    def test_skips_dead_work_and_preserves_ssa_dependencies(self):
        g = analyze("""def golden(x, unused):
    dead = unused * 2
    y = x ** 2
    x = -y
    return x + y.sqrt()
""", {**X, "unused": tensor(6)})
        self.assertEqual([t["name"] for t in g["tensors"]], ["x", "out0"])
        self.assertEqual([n["op"] for n in g["nodes"]], ["input", "square", "neg", "sqrt", "add"])
        seen = set()
        for n in g["nodes"]:
            self.assertTrue(set(n["args"]) <= seen)
            seen.add(n["id"])

    def test_reject_dynamic_or_ambiguous_semantics(self):
        for expr in ("x.mean(x.shape[-1])", "x.sum(2)", "x.sum(dim=-3)", "x.mean(1, keepdim=1)",
                     "x.amax((1, -1))", "x.sum(())", "x.sum(False)", "x.sum(1, dim=0)",
                     "torch.softmax(x)", "torch.softmax(x, dim=(1,))", "torch.max(x, dim=1)",
                     "x.sum(dtype=torch.float64)", "x.exp(out=x)", "np.rsqrt(x)", "torch.sqrt(np.exp(x))",
                     "x + 1e999", "x + False", "x + unknown", "x ** 3", "x[:]", "x", "x.float()",
                     "torch.nn.functional.dropout(x)", "x if x else -x"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                analyze("def golden(x): return " + expr, X)
        for src in ("def golden(x): y=x*2; return y, y.float()", "def golden(x): x.add_(1); return x*2",
                    "def golden(x, x): return x*2", "def golden(x): torch=x; return torch.sqrt(x)",
                    "import numpy as torch\ndef golden(x): return torch.square(x)",
                    "def golden(x): pass", "def golden(x): return", "def golden(x): return x +"):
            with self.subTest(src=src), self.assertRaises(ValueError):
                analyze(src, X)

    def test_invalid_signatures(self):
        for inputs in (None, {}, {"x": {}}, {"y": tensor(1)}, {"x": tensor(-1)}, {"x": tensor(0)},
                       {"x": tensor("N")}, {"x": tensor(True)}, {"x": tensor(32, dtype="fp8")},
                       {"x": tensor(32, dtype=[])}, {"x": tensor(1 << 62, 8)}):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                analyze("def golden(x): return x+1", inputs)

    def test_never_executes_submitted_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "marker"
            effect = f"open({str(marker)!r}, 'w')"
            for src in (f"{effect}\ndef golden(x): return x+1", f"def golden(x): return {effect}",
                        f"@{effect}\ndef golden(x): return x+1", f"def golden(x: {effect}): return x+1",
                        f"def golden(x, eps={effect}): return x+eps", "import os\ndef golden(x): return x+1"):
                with self.subTest(src=src), self.assertRaises(ValueError):
                    analyze(src, X)
                self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
