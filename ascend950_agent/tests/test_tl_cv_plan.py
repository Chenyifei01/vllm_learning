"""Replay generated MIX tile addresses and logical copies without TileLang or a device."""

import ast
import operator
import unittest
from collections import Counter
from itertools import combinations, product
from pathlib import Path

from ascend950_agent.judge import read_case
from ascend950_agent.tl.plan import expand, load, make
from ascend950_agent.tl.policy import direction


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "offline"
CASES = ("matmul_relu", "relu_matmul_relu")
PROFILE = dict(experiment=dict(direction="tiling", basis="aic_cube_mean_us", value=4))
KNOBS = ("tile", "width", "blocks", "stages", "reuse")


def example(name, shape=None, **target):
    source, spec = EXAMPLES / (name + ".py"), EXAMPLES / (name + ".json")
    if shape is None:
        return load(source, spec)
    m, k, n = shape
    config = read_case(spec)
    config["inputs"]["x"]["shape"] = [m, k]
    config["inputs"]["w"]["shape"] = [k, n]
    config["target"].update(target)
    return make(source.read_text(encoding="utf-8"), config)


def integer(node, env):
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant):
        return node.value
    ops = {ast.Add: operator.add, ast.Mult: operator.mul, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
    return ops[type(node.op)](integer(node.left, env), integer(node.right, env))


def region(node, env):
    result = []
    for s in node.slice.elts:
        if s.step is not None:
            raise AssertionError("Expected a contiguous slice")
        full = s.lower is None and s.upper is None
        result.append(None if full else (integer(s.lower, env), integer(s.upper, env)))
    return tuple(result)


class MixPlanTests(unittest.TestCase):
    def check_variant(self, design, v):
        m, k, n = design["m"], design["k"], design["n"]
        bm, bn, blocks, stages, reuse = (v[key] for key in KNOBS)
        self.assertIn((bm, bn), {(64, 64), (128, 64), (128, 128)})
        self.assertEqual((m % bm, n % bn), (0, 0))
        self.assertIn(stages, (1, 2))
        self.assertIn(reuse, ("none", "left", "right"))
        tiles = (m // bm) * (n // bn)
        steps, tail = divmod(tiles, blocks)
        self.assertEqual(tail, 0)
        self.assertGreaterEqual(steps, stages)
        if reuse != "none":
            self.assertGreater(steps, 1)
        pre = design["pre_relu"]
        left_depth = 1 if reuse == "left" else stages
        right_depth = 1 if reuse == "right" else stages
        # Each AIV holds two half tiles. Pipeline buffers affect storage, not traffic.
        ub = 2 * (bm // 2) * bn * 4 * stages
        if pre:
            ub += 2 * (bm // 2) * k * 2 * left_depth
        self.assertEqual(v["ub_bytes"], ub)
        self.assertLessEqual(ub, design["target"]["ub_budget_bytes"])
        self.assertEqual(v["l1_bytes"], 2 * k * (left_depth * bm + right_depth * bn))
        self.assertEqual(v["l0c_bytes"], bm * bn * 4 * stages)

        kernel, = (node for node in ast.walk(ast.parse(v["source"])) if isinstance(node, ast.With)
                   and node.items[0].context_expr.func.attr == "Kernel")
        self.assertEqual(ast.literal_eval(kernel.items[0].context_expr.args[0]), blocks)
        loop, = (node for node in kernel.body if isinstance(node, ast.For))
        self.assertEqual(ast.literal_eval(loop.iter.args[0]), steps)
        self.assertEqual(loop.iter.func.attr, "serial" if stages == 1 else "Pipelined")
        if stages > 1:
            self.assertEqual({kw.arg: ast.literal_eval(kw.value) for kw in loop.iter.keywords}, {"num_stages": stages})

        # Replay the emitted arithmetic and slices. A hoisted load stays valid
        # only for this block and must match every subsequent output tile.
        copies = {item["line"]: item for item in v["routes"]["copies"]}
        outputs, traffic = Counter(), Counter()

        def visit(nodes, env, loaded):
            for node in nodes:
                if isinstance(node, ast.For):
                    for step in range(steps):
                        env[node.target.id] = step
                        visit(node.body, env, loaded)
                elif isinstance(node, ast.Assign) and node.targets[0].id in ("row", "col", "work"):
                    env[node.targets[0].id] = integer(node.value, env)
                elif node.lineno in copies:
                    item = copies[node.lineno]
                    traffic[item["route"]] += item["logical_bytes"]
                    src, dst = node.value.args
                    if item["src_space"] == "GM":
                        loaded[src.value.id] = region(src, env)
                    if item["dst_space"] == "GM":
                        rows, cols = region(dst, env)
                        self.assertEqual(loaded, {"a": (rows, None), "b": (None, cols)})
                        outputs[rows, cols] += 1

        for bx in range(blocks):
            visit(kernel.body, {kernel.items[0].optional_vars.id: bx}, {})
        expected = Counter(((i, i + bm), (j, j + bn)) for i, j in product(range(0, m, bm), range(0, n, bn)))
        self.assertEqual(outputs, expected)
        left = 2 * bm * k * (blocks if reuse == "left" else tiles)
        right = 2 * bn * k * (blocks if reuse == "right" else tiles)
        for route, amount in {"GM->L1": right if pre else left + right, "GM->UB": left if pre else 0,
                              "UB->L1": left if pre else 0, "L0C->UB": 4 * m * n, "UB->GM": 4 * m * n}.items():
            self.assertEqual(traffic[route], amount, route)
            self.assertEqual(v[route.lower().replace("->", "_to_") + "_bytes"], amount, route)
        self.assertEqual(traffic["L0C->GM"], 0)

    def check_expansion(self, design, winner=None):
        expanded, evidence = expand(design, PROFILE, winner)
        variants = expanded["variants"]
        offset = len(design["variants"])
        self.assertEqual(variants[:offset], design["variants"])
        self.assertEqual([v["id"] for v in variants], list(range(len(variants))))
        self.assertEqual(len({tuple(v[k] for k in KNOBS) for v in variants}), len(variants))
        self.assertLessEqual(len(variants), 24)
        self.assertEqual(evidence["added"], [{k: val for k, val in v.items() if k != "source"}
                                             for v in variants[offset:]])
        for v in variants[0 if winner is None else offset:]:
            with self.subTest(winner=winner, version=v["id"]):
                self.check_variant(design, v)
        return expanded

    def test_examples_and_all_winning_tiles(self):
        for name in CASES:
            with self.subTest(example=name):
                initial = example(name)
                self.assertEqual(initial["kind"], "matmul_relu")
                self.assertEqual(initial["pre_relu"], name == "relu_matmul_relu")
                first = self.check_expansion(initial)
                self.assertEqual({v["reuse"] for v in first["variants"]}, {"none", "left", "right"})
                for winner in (v["id"] for v in initial["variants"] if v["stages"] == 2):
                    final = self.check_expansion(first, winner)
                    self.assertGreater(len(final["variants"]), len(first["variants"]))

    def test_full_budget_and_single_variable_classification(self):
        initial = example(CASES[1], (512, 128, 512), aic=8, aiv=16)
        first = self.check_expansion(initial)
        variants = self.check_expansion(first, 1)["variants"]
        self.assertEqual(len(variants), 24)
        categories = dict(tile="tiling", width="tiling", blocks="tiling", stages="pipeline", reuse="algorithm")
        for a, b in combinations(variants, 2):
            changed = [k for k in KNOBS if a[k] != b[k]]
            expected = categories[changed[0]] if len(changed) == 1 else "control"
            self.assertEqual(direction(a, b), expected, (a["id"], b["id"]))

    def test_no_feedback_without_a_reliable_observation(self):
        initial = example(CASES[0])
        first, _ = expand(initial, PROFILE)
        for profile in ({}, dict(experiment=None), dict(experiment=dict(direction="unknown")),
                        dict(experiment=dict(PROFILE["experiment"], direction="unknown")),
                        dict(experiment=dict(direction="tiling")),
                        dict(PROFILE, issue="incomplete")):
            for design, winner in ((initial, None), (first, 1)):
                result, evidence = expand(design, profile, winner)
                self.assertEqual(result, design)
                self.assertFalse(evidence["added"])

    def test_small_inputs_and_ub_boundary(self):
        for name, k, budget in ((CASES[0], 16, 16384), (CASES[1], 128, 32768)):
            with self.assertRaises(ValueError):
                example(name, (64, k, 64), ub_budget_bytes=budget - 1)
            tiny = self.check_expansion(example(name, (64, k, 64), ub_budget_bytes=budget))
            self.assertEqual(len(tiny["variants"]), 1)
            self.assertEqual(tiny["variants"][0]["ub_bytes"], budget)
        for k in (16, 48, 256):
            with self.subTest(k=k):
                first = self.check_expansion(example(CASES[0], (384, k, 192), aic=4, aiv=8))
                self.check_expansion(first, 1)
        with self.assertRaises(ValueError):
            example(CASES[1], (64, 64, 64))
