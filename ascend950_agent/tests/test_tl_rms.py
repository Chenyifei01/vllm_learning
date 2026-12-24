"""Host tests for RMSNorm recognition, row coverage, and reference numerics."""

import ast
import unittest
from pathlib import Path

import numpy as np

from ascend950_agent.judge import read_case
from ascend950_agent.offline.agent import prepare
from ascend950_agent.tl import rms


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "offline" / "rmsnorm.py"
SOURCE = EXAMPLE.read_text(encoding="utf-8")


def plan(source=SOURCE, rows=16, cols=256, aiv=4, budget=196608, dtype="fp32"):
    spec = read_case(EXAMPLE.with_suffix(".json"))
    spec["inputs"]["x"] = dict(shape=[rows, cols], dtype=dtype)
    spec["inputs"]["gamma"] = dict(shape=[cols], dtype=dtype)
    spec["target"].update(aiv=aiv, ub_budget_bytes=budget)
    return prepare(source, spec)


class RmsTests(unittest.TestCase):
    def test_example_emits_complete_orthogonal_grid(self):
        d = rms.design(prepare(SOURCE, read_case(EXAMPLE.with_suffix(".json"))))
        self.assertEqual(d["inputs"], [4096**2, 4096])
        self.assertEqual(d["size"], 4096**2)
        self.assertEqual(d["kind"], "rmsnorm")
        self.assertEqual(d["eps"], 1e-6)
        self.assertEqual([(v["blocks"], v["tile"], v["stages"]) for v in d["variants"]],
                         [(b, t, s) for b in (32, 256) for t in (1, 2) for s in (1, 2)])
        for index, v in enumerate(d["variants"]):
            self.assertEqual((v["id"], v["mode"]), (index, "SIMT"))
            self.assertEqual(v["ub_bytes"], 16384 * (1 + 2 * v["tile"] * v["stages"]))
            source = v["source"]
            self.assertIn(f"T.Kernel({v['blocks']})", source)
            self.assertIn(f"step * {v['blocks']} + bx", source)
            tree = ast.parse(source)
            compile(tree, "generated.py", "exec")
            funcs = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)]
            self.assertEqual([f.name for f in funcs], ["build", f"tl_rms_v{index}"])
            self.assertEqual([a.arg for a in funcs[1].args.args], ["x", "w", "y"])
            self.assertEqual("T.Pipelined" in source, v["stages"] == 2)
            self.assertEqual("T.annotate_buffer_versions" in source, v["stages"] == 2)
            self.assertIn("T.finalize_reducer", source)
            self.assertNotIn("target=", source)

    def test_equivalent_square_and_nondefault_epsilon(self):
        for square in ("x ** 2", "x.square()", "torch.square(x)"):
            with self.subTest(square=square):
                source = SOURCE.replace("x * x", square).replace("1e-6", "2e-5")
                d = rms.design(plan(source))
                self.assertEqual(d["eps"], 2e-5)
                self.assertIn("2e-05", d["variants"][0]["source"])

    def test_near_misses_are_not_normalization(self):
        for old, new in (("x * x", "x * gamma"), ("x * x", "x + x"),
                         ("dim=-1", "dim=0"), ("keepdim=True", "keepdim=False"),
                         ("rsqrt", "sqrt"), ("mean", "sum"), ("+ eps", "- eps"),
                         ("x * inv_rms * gamma", "gamma * inv_rms * x"),
                         ("x * inv_rms * gamma", "x * inv_rms * gamma, inv_rms")):
            with self.subTest(new=new):
                self.assertIsNone(rms.design(plan(SOURCE.replace(old, new), rows=256)))

    def test_shapes_and_budgets_are_enforced(self):
        for options in (dict(cols=192), dict(rows=4097, cols=4096), dict(dtype="fp16"),
                        dict(source=SOURCE.replace("1e-6", "0")), dict(aiv=None), dict(budget=3071),
                        dict(source=SOURCE.replace("1e-6", "1e-45")), dict(aiv=1025)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                rms.design(plan(**options))
        tight = rms.design(plan(rows=8, budget=3072))
        self.assertEqual([v["ub_bytes"] for v in tight["variants"]], [3072])

    def test_broadcast_weight_and_input_rank_do_not_change_the_contract(self):
        for x, w in (([16, 256], [1, 256]), ([16, 256], [16, 1]), ([256], [256]),
                     ([3, 16, 256], [256])):
            spec = read_case(EXAMPLE.with_suffix(".json"))
            spec["inputs"]["x"]["shape"] = x
            spec["inputs"]["gamma"]["shape"] = w
            with self.subTest(x=x, w=w):
                self.assertIsNone(rms.design(prepare(SOURCE, spec)))

    def test_second_grid_is_distinct_exact_bounded_and_repeats_all_tiles(self):
        for rows, aiv, expected in ((24, 4, [4, 6]), (60, 4, [4, 15]), (113, 56, [1]),
                                    (65536, 512, [512, 1024]), (65536, 1024, [1024])):
            with self.subTest(rows=rows, aiv=aiv):
                d = rms.design(plan(rows=rows, cols=128, aiv=aiv))
                grids = {}
                for index, v in enumerate(d["variants"]):
                    self.assertEqual(v["id"], index)
                    b, t = v["blocks"], v["tile"]
                    grids.setdefault(b, []).append((t, v["stages"]))
                    self.assertEqual(rows % (b * t), 0)
                    if b > aiv:
                        self.assertGreaterEqual(rows // (b * t), 2)
                self.assertEqual(list(grids), expected)
                self.assertLessEqual(len(d["variants"]), 8)
                self.assertEqual(grids[expected[0]], grids[expected[-1]])
                self.assertEqual(len(grids[expected[0]]), len(set(grids[expected[0]])))

    def test_odd_and_small_rows_have_no_padding_or_duplicate_work(self):
        for rows in (1, 3, 6, 7, 8, 12, 16, 24, 60, 113, 256):
            d = rms.design(plan(rows=rows))
            for v in d["variants"]:
                blocks, tile = v["blocks"], v["tile"]
                steps = rows // (blocks * tile)
                self.assertGreaterEqual(steps, v["stages"])
                self.assertLessEqual(blocks, 1024)
                visited = [(step * blocks + bx) * tile + i
                           for step in range(steps) for bx in range(blocks) for i in range(tile)]
                self.assertEqual(visited, list(range(rows)))

    def test_oracle_broadcast_epsilon_and_seed(self):
        d = rms.design(plan(SOURCE.replace("1e-6", "4e-5"), rows=131))
        (x, w), y = rms.oracle(d, 950)
        for a in (x, w, y):
            self.assertEqual((a.ndim, a.dtype, a.flags.c_contiguous), (1, np.float32, True))
        rows = x.reshape(131, 256).astype(np.float64)
        rms_per_row = np.sqrt(np.linalg.norm(rows, axis=1)**2 / 256 + 4e-5)
        ref = rows * w / rms_per_row[:, None]
        np.testing.assert_allclose(y.reshape(rows.shape), ref, rtol=1e-7, atol=1e-12)
        self.assertTrue(np.isfinite(y).all())
        self.assertTrue(np.all(y[256:512] == 0))
        np.testing.assert_array_equal(rms.oracle(d, 950)[1], y)
        self.assertFalse(np.array_equal(rms.oracle(d, 951)[1], y))
