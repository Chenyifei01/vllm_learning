"""Validate on-chip budgets, controls, and the exceptional MIX counter gate."""

import tempfile
import unittest
from pathlib import Path

from ascend950_agent.judge import read_case
from ascend950_agent.tests.test_tl_cv_replay import profile
from ascend950_agent.tl import pipeline, plan, policy
from ascend950_agent.tl.mix_profile import observe_mix


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "offline" / "attention.py"


class AttentionPlanTests(unittest.TestCase):
    def setUp(self):
        self.spec = read_case(EXAMPLE.with_suffix(".json"))
        self.source = EXAMPLE.read_text(encoding="utf8")

    def test_buffers_and_routes(self):
        d = plan.make(self.source, self.spec)
        variants = d["variants"]
        self.assertEqual([(v["width"], v["stages"]) for v in variants], [(128, 1), (128, 2), (64, 1), (64, 2)])
        self.assertEqual([v["ub_bytes"] for v in variants], [115456, 148480, 90880, 107520])
        for v in variants:
            self.assertEqual(v["blocks"], 28)
            self.assertEqual(v["gm_to_l1_bytes"], (32 + 2 * 128) * 1024 * 28)
            self.assertEqual(v["ub_to_gm_bytes"], 4 * 128 * 3584)
            self.assertEqual(v["ub_to_l1_bytes"], 2 * 512 * 3584)
            self.assertEqual(v["l0c_to_ub_bytes"], 4 * 3584 * 512 * (1 + 128 // v["width"]))
            self.assertEqual(v["routes"]["counts"]["L0C->UB"], 2)
            self.assertEqual(v["routes"]["counts"]["UB->L1"], 1)
            self.assertEqual("T.annotate_buffer_versions" in v["source"], v["stages"] == 2)
        self.assertEqual(variants[1]["l0c_bytes"], 192 * 1024)
        self.assertEqual(variants[1]["l1_bytes"], 192 * 1024)

    def test_no_useless_pipeline_or_overcommit(self):
        for key in ("k", "v"):
            self.spec["inputs"][key]["shape"][0] = 128
        self.assertEqual(len(plan.make(self.source, self.spec)["variants"]), 3)
        self.spec["target"]["ub_budget_bytes"] = 90880
        v, = plan.make(self.source, self.spec)["variants"]
        self.assertEqual((v["width"], v["stages"]), (64, 1))
        self.spec["target"]["ub_budget_bytes"] -= 1
        with self.assertRaises(ValueError):
            plan.make(self.source, self.spec)

    def test_matched_controls_even_with_pilot_zero(self):
        start = plan.make(self.source, self.spec)
        info = {"experiment": {"direction": "algorithm", "basis": "aiv_vec_mean_us", "value": 8}}
        self.assertEqual(plan.expand(start, dict(info, issue="invalid"))[0], start)
        d, _ = plan.expand(start, info)
        final, _ = plan.expand(d, info, 0)
        self.assertEqual(final, plan.expand(d, info, 5)[0])
        variants = final["variants"]
        self.assertEqual(len({v["sha256"] for v in variants}), 16)
        for i in range(16):
            for bit, effect in ((1, "pipeline"), (2, "tiling"), (4, "algorithm"),
                                (8, "algorithm"), (12, "control")):
                self.assertEqual(policy.direction(variants[i], variants[i ^ bit]), effect)
            self.assertEqual("S.vexpdif" in variants[i]["source"], bool(i & 4))
            self.assertEqual("S.vdiv(ones" in variants[i]["source"], bool(i & 8))


class ResidualTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.design = plan.load(EXAMPLE, EXAMPLE.with_suffix(".json"))
        self.v = self.design["variants"][0]

    def record(self, name, block=0, delta=0.125, read_delta=None, cycle=1, overhead=0.25):
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        profile(folder, self.v)
        path = folder / "Memory.csv"
        lines = path.read_text(encoding="utf-8").splitlines()
        lines[0] += ",read_main_memory_datas(KB),write_main_memory_datas(KB),aic_total_cycles"
        for i in range(1, len(lines)):
            row = lines[i].split(",")
            if row[1] == "cube0":
                extra = delta if block is None or int(row[0]) == block else 0
                read = 288 + overhead + (read_delta if read_delta is not None and extra else extra)
                row[2:4] = [str(read), str(extra)]
                lines[i] = ",".join(row + [str(read), str(extra), str(cycle)])
            else:
                lines[i] += ",NA,NA,NA"
        path.write_text("\n".join(lines) + "\n", encoding="utf8")
        return folder

    def test_requires_independent_matching_sample(self):
        folder = self.record("profile-v0")
        first = pipeline.diagnostic(self.design, self.root, 0)
        self.assertTrue(first["issue"])
        self.assertIsNone(first["experiment"])
        self.assertTrue(observe_mix(folder, 28, self.v["gm_to_l1_bytes"])["issue"])
        plan.save(folder / "diagnosis.json", first)
        plan.save(folder / "launch.json", {})
        plan.save(self.root / "launch-v0.json", {})
        folder.rename(self.root / "profile-v0-first")
        self.record("profile-v0")
        with self.assertRaisesRegex(ValueError, "Memory"):
            pipeline.diagnostic(self.design, self.root, 0)
        self.record("profile-v0", block=1, cycle=2)
        self.assertTrue(pipeline.diagnostic(self.design, self.root, 0)["issue"])
        self.record("profile-v0", cycle=2, overhead=1.75)
        second = pipeline.diagnostic(self.design, self.root, 0)
        self.assertIsNone(second["issue"])
        self.assertEqual(second["metrics"]["l0c_to_gm_kb"], 0.125)
        self.assertEqual(second["metrics"]["residual_blocks"], [0])
        self.assertEqual(second["first_attempt"], plan.signature(first))

    def test_unpaired_or_larger_residual_is_blocking(self):
        for delta, read in ((0.125, 0), (0.25, 0.25), (0.0625, 0.0625)):
            self.record("profile-v0", delta=delta, read_delta=read)
            sample = pipeline.diagnostic(self.design, self.root, 0)
            self.assertTrue(sample["issue"])
            self.assertNotIn("residual_blocks", sample["metrics"])

    def test_requires_unaffected_blocks_and_matching_read_volume(self):
        for block, overhead in ((None, 0.25), (0, 6), (0, -1)):
            self.record("profile-v0", block=block, overhead=overhead)
            sample = pipeline.diagnostic(self.design, self.root, 0)
            self.assertTrue(sample["issue"])
            self.assertNotIn("residual_blocks", sample["metrics"])
