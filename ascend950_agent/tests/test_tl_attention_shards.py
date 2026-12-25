"""Check emitted query ownership and the paired uniform controls without a device."""
import ast
from collections import Counter
import operator
from pathlib import Path
import tempfile
import unittest

from ascend950_agent.judge import read_case
from ascend950_agent.tests.test_tl_fine import HINT, confirm
from ascend950_agent.tests.test_tl_policy import EXAMPLES
from ascend950_agent.tl import attention, effects, plan, policy


SOURCE = (EXAMPLES / "attention.py").read_text(encoding="utf-8-sig")


def spec(tiles, *, alpha=False):
    data = read_case(EXAMPLES / "attention.json")
    data["inputs"]["q"]["shape"][0] = 128 * tiles
    if alpha:
        data["experiment"] = "attention_alpha"
    return data


def expanded(initial):
    pilot, _ = plan.expand(initial, HINT)
    final, _ = plan.expand(pilot, HINT, 5)
    return final


def arithmetic(node, **values):
    """Evaluate only integer arithmetic in the two generated indexing expressions."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.BinOp):
        op = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.FloorDiv: operator.floordiv}[type(node.op)]
        return op(arithmetic(node.left, **values), arithmetic(node.right, **values))
    raise AssertionError(ast.dump(node))


class AttentionShardTests(unittest.TestCase):
    def test_minimize_longest_block_preserving_equally_good_uniform_plans(self):
        for tiles in range(1, 129):
            for aic in (1, 2, 7, 20, 28, 32, 56):
                with self.subTest(tiles=tiles, aic=aic):
                    blocks, schedule = attention._partition(tiles, aic)
                    uniform = max(i for i in range(1, aic + 1) if tiles % i == 0)
                    optimum = (tiles + aic - 1) // aic
                    if tiles // uniform == optimum:
                        self.assertEqual((blocks, schedule), (uniform, None))
                    else:
                        self.assertEqual((blocks, schedule["uniform_blocks"]), (aic, uniform))
                        q, r = divmod(tiles, blocks)
                        self.assertEqual(schedule["tiles_by_block"], [q] * (blocks - r) + [q + 1] * r)

    def test_emitted_loop_covers_every_query_tile_once(self):
        for tiles, blocks in ((27, 27), (28, 28), (29, 28), (30, 15), (31, 28), (32, 16), (59, 28),
                              (83, 28), (127, 28)):
            with self.subTest(tiles=tiles):
                design = plan.make(SOURCE, spec(tiles))
                v = design["variants"][1]
                self.assertEqual(v["blocks"], blocks)
                tree = ast.parse(v["source"])
                group, = (n for n in ast.walk(tree) if isinstance(n, ast.For)
                          and isinstance(n.target, ast.Name) and n.target.id == "group")
                self.assertEqual(ast.unparse(group.iter.func), "T.serial")
                self.assertEqual(ast.unparse(group.body[0].targets[0]), "row")
                self.assertEqual(ast.unparse(group).count("T.dual_copy("), 4)
                counts = [arithmetic(group.iter.args[0], bx=bx) for bx in range(blocks)]
                expected = [tiles // blocks] * blocks
                if tiles % blocks:
                    expected = design["query_schedule"]["tiles_by_block"]
                else:
                    self.assertEqual(design, plan.make(SOURCE, spec(tiles), legacy_attention=True))
                self.assertEqual(counts, expected)
                rows = [arithmetic(group.body[0].value, bx=bx, group=i)
                        for bx, count in enumerate(counts) for i in range(count)]
                self.assertEqual(sorted(rows), list(range(0, 128 * tiles, 128)))

    def test_rebuild_only_the_frozen_plan_for_each_digest(self):
        # Whole design digests from the original M=3712 generator before uneven sharding.
        snapshots = [
            (False, "380b6af8b7983178b75f4d7d6408e693045dfa4145b3faab8b0946b1b3ee2bbc",
             "74273b00509d0a3fc8cdc77984802170145892be48c06cda9b5d8af3c7736ef8"),
            (True, "749f34ad0ad2b270e9c8463477e96d9b502df220e77a0a03b966dedfb498fc82",
             "96402f8b11edca6001f8998cb843bc9e55cbd57ca09e849cf972ee7b734755fb"),
        ]
        for alpha, digest, final in snapshots:
            with self.subTest(alpha=alpha), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                data = spec(29, alpha=alpha)
                (root / "golden.txt").write_bytes(SOURCE.encode())
                plan.save(root / "spec.json", data)
                current = plan.make(SOURCE, data)
                self.assertEqual(plan.frozen_plan(root, plan.signature(current)), current)
                old = plan.frozen_plan(root, digest)
                self.assertEqual(old, plan.make(SOURCE, data, legacy_attention=True))
                self.assertNotIn("query_schedule", old)
                self.assertEqual(plan.signature(expanded(old)), final)
                with self.assertRaises(ValueError):
                    plan.frozen_plan(root, "0" * 64)

    def test_alpha_extension_preserves_parent_and_single_factor_controls(self):
        parent = expanded(plan.make(SOURCE, spec(29)))
        initial = plan.make(SOURCE, spec(29, alpha=True))
        pilot, _ = plan.expand(initial, HINT)
        child, evidence = plan.expand(pilot, HINT, 0)
        variants = child["variants"]
        self.assertEqual([len(d["variants"]) for d in (initial, pilot, parent, child)], [4, 8, 20, 32])
        self.assertEqual(variants[:20], [dict(v, alpha_fused=False) for v in parent["variants"]])
        self.assertEqual([v["id"] for v in evidence["added"]], list(range(8, 32)))
        self.assertEqual(child, expanded(initial))
        for i in [12, 13, 14, 15, 24, 25, 26, 27]:
            a, b = variants[i], variants[i + 4]
            self.assertEqual((a["blocks"], b["blocks"]), (28, 1))
            self.assertEqual(policy.direction(a, b), "tiling")
            for key in ("tile", "width", "stages", "fused", "reciprocal", "alpha_fused",
                        "ub_bytes", "l1_bytes", "l0c_bytes", "gm_to_l1_bytes", "ub_to_gm_bytes"):
                self.assertEqual(a[key], b[key])
        with self.assertRaisesRegex(ValueError, "搜索预算"):
            plan.expand(child, HINT, 25)

    def test_tight_ub_keeps_the_matched_multi_block_control(self):
        data = spec(45, alpha=True)
        data["target"]["ub_budget_bytes"] = 90880
        design = plan.make(SOURCE, data)
        self.assertEqual(design["query_schedule"]["tiles_by_block"], [1] * 11 + [2] * 17)
        pilot, _ = plan.expand(design, HINT)
        final, _ = plan.expand(pilot, HINT, 1)
        variants = final["variants"]
        self.assertEqual(len(variants), 8)
        self.assertTrue(all((v["width"], v["stages"], v["ub_bytes"]) == (64, 1, 90880) for v in variants))
        self.assertEqual(Counter((v["blocks"], v["alpha_fused"]) for v in variants
                                 if v["fused"] and v["reciprocal"]),
                         Counter({(28, False): 1, (28, True): 1, (15, False): 1, (15, True): 1}))

    def test_holdout_compares_all_32_versions_including_uniform_peer(self):
        design = expanded(plan.make(SOURCE, spec(31, alpha=True)))
        costs = [120] * 32
        costs[13], costs[25] = 100, 99.25
        result = confirm(design, costs, min_gain=0.005)
        self.assertTrue(result["complete"])
        self.assertEqual([r["version"] for r in result["rounds"]], [13, 25])
        self.assertEqual([t.get("passes", 1) for t in result["case"]["tensors"]], [1, 31, 31, 1])
        peers = {e["version"]: e for e in effects.summarize(design, result)}
        self.assertEqual(set(peers), set(range(32)) - {25})
        self.assertEqual(peers[29]["changed"], ["blocks"])
        self.assertTrue(peers[29]["single"])
        self.assertEqual(peers[13]["changed"], ["alpha_fused"])
        self.assertFalse(peers[17]["single"])
        pairs = Counter(map(tuple, policy.groups(25, list(peers), 32, 950, True)))
        self.assertEqual(pairs[(25,)], 32)
        for other in peers:
            self.assertEqual((pairs[25, other], pairs[other, 25]), (16, 16))
