"""Check TileLang pointwise generation and NumPy references without a compiler or NPU."""

import ast
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ascend950_agent.judge import read_case
from ascend950_agent.offline.agent import prepare
from ascend950_agent.tl import point


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "offline" / "fused.py"


def design(source="def golden(x): return x.square()", size=64, inputs=None, dtype="fp32",
           aiv=56, budget=196608):
    shapes = inputs or {"x": [size]}
    spec = dict(operator="Pointwise", inputs={k: dict(shape=v, dtype=dtype) for k, v in shapes.items()},
                target=dict(soc="Ascend950DT", aiv=aiv, ub_budget_bytes=budget))
    return point.design(prepare(source, spec))


class PointTests(unittest.TestCase):
    def test_fused_example_covers_prime_row_count(self):
        d = point.design(prepare(EXAMPLE.read_text(encoding="utf-8"), read_case(EXAMPLE.with_suffix(".json"))))
        self.assertEqual((d["kind"], d["size"], d["inputs"]), ("pointwise", 257 * 4096, [257 * 4096] * 3))
        grid = {(v["mode"], v["stages"], v["tile"]) for v in d["variants"]}
        self.assertEqual(grid, {(mode, stages, tile) for mode in ("SIMD", "SIMT")
                                for stages in (1, 2) for tile in (1024, 2048)})
        self.assertEqual(len(grid), len(d["variants"]))
        for index, v in enumerate(d["variants"]):
            self.assertEqual((v["id"], v["blocks"]), (index, 257))
            self.assertEqual(v["ub_bytes"], 4 * 4 * v["tile"] * v["stages"])
            src = v["source"]
            tree = ast.parse(src)
            compile(tree, "point.py", "exec")
            functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
            self.assertEqual([f.name for f in functions], ["build", f"tl_fused_v{index}"])
            self.assertEqual(len(functions[1].args.args), 4)
            self.assertIn("with T.Kernel(257)", src)
            self.assertEqual("T.Pipelined" in src, v["stages"] == 2)
            self.assertEqual("T.annotate_buffer_versions" in src, v["stages"] == 2)
            self.assertNotIn("target=", src)
            if v["mode"] == "SIMD":
                self.assertIn("T.SimdVF()", src)
                self.assertEqual(src.count("T.simd.vld("), 3)
                self.assertEqual(src.count("T.simd.vsts("), 1)
                self.assertIn(f"T.serial({v['tile'] // 64})", src)
            else:
                self.assertIn(f"T.SimtVF(threads={v['threads']})", src)
                self.assertIn(f"T.Parallel({v['tile']})", src)
                self.assertNotIn("T.simd.", src)
        (x, y, z), expected = point.oracle(d, 950)
        np.testing.assert_array_equal(expected, (x + y) * z + np.square(x))

    def test_partition_covers_each_aligned_vector_once(self):
        for groups in (1, 2, 3, 7, 55, 56, 57, 113, 511, 1024, 1031):
            with self.subTest(groups=groups):
                runs = design(size=groups * 64)["variants"]
                self.assertTrue(runs)
                for v in runs:
                    tile, blocks = v["tile"], v["blocks"]
                    self.assertEqual(tile % 64, 0)
                    width = tile // 64
                    steps = groups // (blocks * width)
                    self.assertGreaterEqual(steps, v["stages"])
                    self.assertTrue(1 <= blocks <= min(groups, 8 * 56))
                    self.assertIn(f"base = (t * {blocks} + bx) * {tile}", v["source"])
                    starts = [(t * blocks + b) * width for t in range(steps) for b in range(blocks)]
                    self.assertEqual(starts, list(range(0, groups, width)))
                    self.assertEqual(starts[-1] + width, groups)
        self.assertEqual(design(size=2**24)["size"], 2**24)

    def test_budget_includes_all_queues_and_buffer_versions(self):
        for count in range(1, 5):
            names = list("abcd"[:count])
            source = f"def golden({', '.join(names)}): return {' + '.join(names)} + 0.5"
            inputs = {name: [2048] for name in names}
            minimum = (count + 1) * 64 * 4
            with self.subTest(inputs=count):
                with self.assertRaises(ValueError):
                    design(source, inputs=inputs, aiv=1, budget=minimum - 1)
                for budget in (minimum, 2 * minimum - 1, 2 * minimum):
                    runs = design(source, inputs=inputs, aiv=1, budget=budget)["variants"]
                    self.assertEqual({v["stages"] for v in runs}, {1, 2} if budget == 2 * minimum else {1})
                    for v in runs:
                        self.assertEqual(v["ub_bytes"], (count + 1) * 4 * v["tile"] * v["stages"])
                        self.assertLessEqual(v["ub_bytes"], budget)
                        self.assertEqual(v["source"].count("T.alloc_shared("), count + 1)

    def test_scalar_and_reused_local_are_lowered_once(self):
        source = ("def golden(operand, alpha=-0.25):\n"
                  "    common = operand * alpha + 2.0\n"
                  "    return common * common - common\n")
        d = design(source, inputs={"operand": [2, 64]})
        (x,), result = point.oracle(d, 17)
        intermediate = x * np.float32(-.25) + np.float32(2)
        np.testing.assert_array_equal(result, intermediate * intermediate - intermediate)
        for v in d["variants"]:
            src = v["source"]
            compile(src, "point.py", "exec")
            for user_name in ("operand", "alpha", "common"):
                self.assertNotIn(user_name, src)
            self.assertEqual(src.count("T.float32(-0.25)"), 1)
            self.assertEqual(src.count("T.float32(2.0)"), 1)
            if v["mode"] == "SIMD":
                self.assertEqual(src.count("T.simd.vld("), 1)
                self.assertEqual(src.count("T.simd.vadd("), 1)
                self.assertEqual(src.count("T.simd.vmul("), 2)

    def test_unary_ops_seed_and_reference_domain(self):
        source = "def golden(x): return x.sqrt() - x.exp() + (-x).sinh()"
        d = design(source, size=1024)
        (x,), ref = point.oracle(d, 42)
        for a in (x, ref):
            self.assertEqual((a.shape, a.dtype, a.flags.c_contiguous), ((1024,), np.float32, True))
        self.assertTrue(np.all(x >= 0))
        np.testing.assert_allclose(ref, np.sqrt(x) - np.exp(x) + np.sinh(-x), atol=5e-7)
        np.testing.assert_array_equal(point.oracle(d, 42)[1], ref)
        self.assertFalse(np.array_equal(point.oracle(d, 43)[1], ref))
        with np.errstate(invalid="ignore", over="ignore"):
            for exp in ("(x - 1).sqrt()", "(x + 1000).exp()"):
                with self.subTest(exp=exp), self.assertRaises(ValueError):
                    point.oracle(design(f"def golden(x): return {exp}"), 42)

    def test_incompatible_shapes_and_contracts_are_rejected(self):
        for options in (
            dict(size=63), dict(size=65), dict(size=2**24 + 64), dict(aiv=1025), dict(budget=None),
            dict(dtype="fp16"), dict(dtype="bf16"), dict(source="def golden(x): return x / 2"),
            dict(source="def golden(x): return x + x, x * x"),
            dict(source="def golden(x): return x" + " + x" * 13),
            dict(source="def golden(x, y): return x + y", inputs={"x": [2, 64], "y": [64]}),
            dict(source="def golden(x, y): return x * x", inputs={"x": [64], "y": [64]}),
            dict(source="def golden(a,b,c,d,e): return a+b+c+d+e", inputs={k: [64] for k in "abcde"}),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                design(**options)

    def test_user_source_is_not_executed(self):
        for source in (
            "print('probe')\ndef golden(x): return x + x",
            "def golden(x, alpha=print('probe')): return x * alpha",
            "def golden(x): return print('probe')",
        ):
            with self.subTest(source=source), patch("builtins.print") as marker:
                with self.assertRaises(ValueError):
                    design(source)
                marker.assert_not_called()
