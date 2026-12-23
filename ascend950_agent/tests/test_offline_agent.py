"""Golden-to-design checks on host. Optional local CANNBot checks need no device."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from ascend950_agent.judge import read_case
from ascend950_agent.offline import cannbot
from ascend950_agent.offline.agent import prepare, profiles, verify, write_plan


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "offline"


def example(name, **kwargs):
    return prepare((EXAMPLES / f"{name}.py").read_text(encoding="utf-8"),
                   read_case(EXAMPLES / f"{name}.json"), **kwargs)


def spec(**inputs):
    return dict(operator="Custom", target=dict(soc="Ascend950PR", aiv=7, ub_budget_bytes=32768),
                inputs={k: dict(shape=list(v), dtype="fp32") for k, v in inputs.items()})


class TestOfflineAgent(unittest.TestCase):
    def test_examples(self):
        r = example("rmsnorm")
        self.assertEqual(r["analysis"]["family"], "reduction")
        self.assertIn("Broadcast", r["analysis"]["tags"])
        self.assertEqual(r["next"]["direction"], "tiling")
        self.assertFalse(r["eligible_near_bound"])
        self.assertEqual(r["design"]["partition"]["heaviest"], 74)
        a, b, *_ = r["design"]["candidates"]
        self.assertEqual(a["plan_read_bytes"] - b["plan_read_bytes"],
                         (a["tiles"] - 56) * 4096 * 4)
        self.assertFalse(r["design"]["codegen_supported"])
        self.assertEqual(example("softmax")["analysis"]["family"], "softmax")
        matmul = example("matmul")
        self.assertEqual(matmul["analysis"]["work"][0]["multiply_accumulates"], 192 * 4096 * 512)
        self.assertEqual(matmul["design"]["status"], "NEEDS_DESIGN")
        self.assertFalse(example("sinh")["design"]["codegen_supported"])

    def test_no_invented_capacities(self):
        s = spec(x=[32, 4096])
        src = "def golden(x): return x.sum(dim=-1)"
        s["target"]["ub_budget_bytes"] = 256
        d = prepare(src, s)["design"]
        self.assertEqual(d["status"], "REPLAN_SPLIT")
        self.assertGreater(d["one_unit"]["total_bytes"], 256)
        self.assertFalse(d["candidates"])
        del s["target"]["aiv"]
        self.assertEqual(prepare(src, s)["design"]["status"], "NEEDS_BUDGET")
        s["inputs"]["x"]["layout"] = "NZ"
        with self.assertRaises(ValueError):
            prepare(src, s)

    def test_disjoint_domains_and_ambiguity(self):
        for src, inputs in [
            ("def golden(x,y): return x*x, y*y", spec(x=[64], y=[4096])),
            ("def golden(x): return x.sum(dim=0)", spec(x=[32, 100])),
            ("def golden(x): return x + x.sum(dim=-1)", spec(x=[128, 128])),
        ]:
            self.assertEqual(prepare(src, inputs)["design"]["status"], "NEEDS_DESIGN")
        with self.assertRaises(ValueError):
            prepare("def golden(x): return x.max(axis=-1)", spec(x=[12, 16]))
        small = prepare("def golden(x): return x*x", spec(x=[64]))
        self.assertEqual(small["next"]["direction"], "measure")

    def test_capacity_and_tails(self):
        for n in (1, 63, 64, 65, 128, 256, 4097, 127 * 64):
            r = prepare("def golden(x,y): return x*y+x", spec(x=[n], y=[n]))
            d = r["design"]
            self.assertEqual(d["codegen_supported"], n % 64 == 0)
            parts = d["partition"]
            units = parts["units_per_block"] * parts["blocks"] + parts["extra_blocks"]
            self.assertEqual(units, (n + 63) // 64)
            for c in d["candidates"]:
                self.assertTrue(0 < c["total_bytes"] <= 32768)
                self.assertEqual(c["plan_read_bytes"], n * 8)
                if d["codegen_supported"]:
                    self.assertEqual(c["total_bytes"], 3 * c["tile_units"] * 256 * c["buffers"])

    def test_generator_verification_and_non_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "plan"
            r = example("fused")
            written = write_plan(folder, r)
            self.assertEqual(len(written["generated"]), 2)
            self.assertTrue(verify(folder, example("fused"))["verified"])
            with self.assertRaises(FileExistsError):
                write_plan(folder, r)
            (folder / "generated_v0.h").write_text("changed")
            with self.assertRaises(ValueError):
                verify(folder, r)
            with self.assertRaises(ValueError):
                example("fused", tools=Path(tmp))

    @unittest.skipUnless(shutil.which("g++"), "主机代码生成验证需要 g++")
    def test_real_host_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "new"
            plan = prepare("def golden(x,y): return (x+y)*x", spec(x=[13, 64], y=[13, 64]))
            report = write_plan(directory, plan, check_host=True)
            self.assertEqual([r["checked"] for r in report["host_check"]["results"]], [832, 832])
            self.assertFalse(report["host_check"]["device_verified"])
            self.assertFalse(report["eligible_near_bound"])

    def test_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)
            (f / "OpBasicInfo.csv").write_text("Op Name,Block Dim,Task Duration(us)\ngenerated_op,7,13\n")
            (f / "PipeUtilization.csv").write_text("block_id,aiv_scalar_time(us)\n" +
                                                   "".join(f"{i},3\n" for i in range(7)))
            src = "def golden(x): return x*x"
            s = spec(x=[8192])
            r = prepare(src, s, profile=f)
            self.assertFalse(r["profile_linked"])
            self.assertEqual(r["next"]["basis"], "model")
            self.assertNotIn("timing", r)
            binding = f / "binding.json"
            binding.write_text(json.dumps(dict(scenario_id=r["scenario_id"], build="v1", blocks=7,
                                               kernel="generated_op", csv_sha256=r["profile"]["csv_sha256"])))
            linked = prepare(src, s, profile=f, binding=binding)
            self.assertTrue(linked["profile_linked"])
            self.assertEqual(linked["next"]["basis"], "profile")
            self.assertFalse(linked["eligible_near_bound"])
            with self.assertRaises(ValueError):
                prepare(src + "\n", s, profile=f, binding=binding)
            (f / "PipeUtilization.csv").write_text("block_id,aiv_scalar_time(us)\n0,4\n")
            with self.assertRaises(ValueError):
                prepare(src, s, profile=f, binding=binding)

    @unittest.skipUnless((cannbot.skills_dir() / cannbot.DESIGN).is_file(), "需本地 CANNBot 配槽工具")
    def test_cannbot_recompute(self):
        for name in ("fused", "rmsnorm", "softmax"):
            d = example(name, tools=cannbot.skills_dir())["design"]
            self.assertEqual(d["evidence"]["result"]["status"], "passed")
            self.assertEqual(d["evidence"]["input"], d["buffer_request"])
            for c in d["candidates"]:
                self.assertLessEqual(c["total_bytes"], 196608)

    @unittest.skipUnless((cannbot.skills_dir() / cannbot.PROFILE).is_file(), "需本地 CANNBot 采集解析器")
    def test_cannbot_profile(self):
        data = ROOT.parent / "1216didi_tilelang_training/assets/data"
        paths = [next((data / n).glob("OPPROF*"), None)
                 for n in ("sinh_simd_4096", "sinh_simd_pipelined_4096")]
        if not all(paths):
            self.skipTest("缺少历史采集")
        result = profiles(paths, cannbot.skills_dir())
        for side in ("left", "right"):
            self.assertTrue(result[side]["crosscheck"]["matched"])
            self.assertTrue(result[side]["diagnostic_only"])
