"""Host-only regression tests for row Softmax planning and profile feedback."""
import unittest
from pathlib import Path

from ascend950_agent.judge import read_case
from ascend950_agent.tl.plan import expand, make


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "offline" / "softmax.py"
SOURCE = EXAMPLE.read_text(encoding="utf-8")


def example(cols=None, budget=None):
    spec = read_case(EXAMPLE.with_suffix(".json"))
    if cols is not None:
        spec["inputs"]["x"]["shape"][1] = cols
    if budget is not None:
        spec["target"]["ub_budget_bytes"] = budget
    return make(SOURCE, spec)


def config(v):
    return v["blocks"], v["mode"], v["stages"], v["normalize"]


class SoftmaxPlanTests(unittest.TestCase):
    def test_exact_transfers_and_padded_buffers(self):
        for design, cols, span in ((example(), 4093, 4096), (example(4096), 4096, 4096), (example(1), 1, 128)):
            self.assertEqual((design["kind"], design["rows"], design["cols"]), ("softmax", 1001, cols))
            self.assertEqual(design["inputs"], [1001 * cols])
            self.assertEqual({v["mode"] for v in design["variants"]}, {"SIMT", "SIMD"})
            for v in design["variants"]:
                with self.subTest(cols=cols, config=config(v)):
                    src, blocks, stages = v["source"], v["blocks"], v["stages"]
                    self.assertEqual(1001 % blocks, 0)
                    self.assertIn(f"T.Kernel({blocks})", src)
                    steps = 1001 // blocks
                    loop = f"T.serial({steps})" if stages == 1 else f"T.Pipelined({steps}, num_stages={stages})"
                    self.assertIn(f"for step in {loop}", src)
                    self.assertIn(f"base = (step * {blocks} + bx) * {cols}", src)
                    self.assertEqual(src.count("T.copy("), 2)
                    self.assertIn(f"T.copy(x[base:base + {cols}], src[:{cols}])", src)
                    self.assertIn(f"T.copy(dst[:{cols}], y[base:base + {cols}])", src)
                    self.assertEqual(src.count(f'T.alloc_shared(({span},), "float32")'), 2)
                    self.assertEqual(v["ub_bytes"], 2 * span * 4 * stages)
                    self.assertLessEqual(v["ub_bytes"], design["target"]["ub_budget_bytes"])
                    if v["mode"] == "SIMT":
                        self.assertIn(f'T.if_then_else(j < {cols}, src[j], -T.infinity("float32"))', src)
                        self.assertIn("T.reduce_max(values, top, dim=0)", src)
                        self.assertIn("T.reduce_sum(numer, total, dim=0)", src)
                    else:
                        self.check_simd(src, cols)

    def check_simd(self, src, cols):
        full, tail = divmod(cols, 64)
        if full:
            self.assertEqual(src.count(f"T.serial({full})"), 3)
        else:
            self.assertNotIn("T.serial(0)", src)
            self.assertNotIn("src[j * 64]", src)
        if tail:
            self.assertIn(f'T.simd.vcmps(lanes, T.int32({tail}), mask, op="lt")', src)
            self.assertIn(f"T.simd.vsel(T.simd.vld(src[{full * 64}]), low, valid)", src)
            self.assertIn("T.simd.vexp(T.simd.vsub(last, top, valid), valid)", src)
            self.assertIn(f"T.simd.vsts(dst[{full * 64}], T.simd.vdiv(last_exp, factor, valid), valid)", src)
        else:
            self.assertNotIn("T.simd.vcmps", src)
            self.assertNotIn("last_exp", src)

    def test_budget_must_fit_both_padded_rows(self):
        one_stage = 2 * 4096 * 4
        with self.assertRaisesRegex(ValueError, "UB"):
            example(budget=one_stage - 1)
        tight = example(budget=one_stage)
        self.assertEqual({(v["stages"], v["ub_bytes"]) for v in tight["variants"]}, {(1, one_stage)})

    def test_tiling_and_pipeline_feedback_keep_the_same_controls(self):
        first = dict(experiment=dict(direction="algorithm", basis="aiv_vec_mean_us"))
        design, _ = expand(example(), first)
        winner = 11
        self.assertEqual(config(design["variants"][winner]), (143, "SIMD", 2, "reciprocal"))
        required = {(91, "SIMD", stages, norm) for stages in (2, 3) for norm in ("divide", "reciprocal")}
        controls = {}
        for direction, basis in (("tiling", "aiv_vec_max_over_mean"), ("pipeline", "aiv_mte2_mean_us")):
            profile = dict(experiment=dict(direction=direction, basis=basis))
            final, feedback = expand(design, profile, winner)
            variants = final["variants"]
            offset = len(design["variants"])
            self.assertEqual(variants[:offset], design["variants"])
            self.assertLessEqual(len(variants), 24)
            self.assertEqual(len({config(v) for v in variants}), len(variants))
            controls[direction] = {config(v) for v in variants[offset:]}
            self.assertEqual(controls[direction], {config(v) for v in feedback["added"]})
            self.assertTrue(required <= controls[direction])
            for v in variants[offset:]:
                op = "vmul" if v["normalize"] == "reciprocal" else "vdiv"
                self.assertIn(f"T.simd.{op}(last_exp, factor, valid)", v["source"])
                depth = v["stages"]
                self.assertIn(f"T.annotate_buffer_versions({{src: {depth}, dst: {depth}}})", v["source"])
                self.assertEqual(v["ub_bytes"], 2 * 4096 * 4 * depth)
        self.assertEqual(controls["tiling"], controls["pipeline"])
