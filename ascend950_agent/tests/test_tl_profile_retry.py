"""Retain suspect Softmax and MIX samples without replaying timing batches."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ascend950_agent.judge import read_case
from ascend950_agent.tests.test_tl_cv_replay import profile as mix_profile
from ascend950_agent.tests.test_tl_policy import example
from ascend950_agent.tests.test_tl_replay import changed, profile
from ascend950_agent.tl import pipeline
from ascend950_agent.tl.plan import expand, make, save, signature


class ProfileRetry(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.design = make("def golden(x): return x.softmax(-1)",
                           dict(operator="Softmax", inputs={"x": dict(shape=[4, 128], dtype="fp32")},
                                target=dict(soc="Ascend950DT", aiv=1, ub_budget_bytes=8192)))

    def collect(self, volumes):
        def once(root, design, i):
            save(root / "launch-v0.json", dict(version=i))
            (root / "profile-v0.log").write_text("launch", encoding="utf8")
            folder = root / "profile-v0"
            folder.mkdir()
            (folder / "Memory.csv").write_text(
                f"block_id,GM_to_UB_datas(KB)\n0,{volumes.pop(0)}\n", encoding="utf8")
            (folder / "PipeUtilization.csv").write_text(
                "block_id,aiv_mte2_time(us),aiv_vec_time(us)\n0,7,3\n", encoding="utf8")
            (folder / "OpBasicInfo.csv").write_text(
                "Op Name,Block Dim,Task Duration(us)\ntl_softmax_v0_kernel,1,15\n", encoding="utf8")
            data = pipeline.diagnostic(design, root, i)
            save(folder / "diagnosis.json", data)
            return data

        with patch.object(pipeline, "_collect_once", once):
            result = pipeline.collect_profile(self.root, self.design, 0)
        self.assertEqual(volumes, [])
        return result

    def test_one_clean_capture_needs_no_retry(self):
        self.assertIsNone(self.collect([2])["issue"])
        self.assertFalse((self.root / "profile-v0-first").exists())

    def test_both_launches_remain_bound_to_the_measurement(self):
        data = self.collect([16, 2])
        self.assertIsNone(data["issue"])
        self.assertIn("first_attempt", data)
        first = self.root / "profile-v0-first"
        self.assertTrue((first / "profile.log").exists())
        for name, keys, value in (("launch.json", ("version",), 1),
                                  ("Memory.csv", (), b"block_id,GM_to_UB_datas(KB)\n0,20\n")):
            with changed(first / name, *keys, value=value), self.assertRaises(ValueError):
                pipeline.diagnostic(self.design, self.root, 0)

    def test_persistent_anomaly_disables_feedback(self):
        data = self.collect([0, 12])
        self.assertTrue(data["issue"])
        self.assertIsNone(data["experiment"])
        self.assertFalse(expand(self.design, data)[1]["added"])

    def test_missing_vector_work_with_valid_volume_is_suspect(self):
        profile(self.root, self.design, 0)
        with changed(self.root / "profile-v0/PipeUtilization.csv",
                     value=b"block_id,aiv_mte2_time(us),aiv_vec_time(us)\n0,7,0\n"):
            self.assertTrue(pipeline.diagnostic(self.design, self.root, 0)["issue"])


class MixProfileRetry(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.design = example("attention")
        self.label = "profile-v0"
        self.last = self.root / self.label
        self.first = self.root / (self.label + "-first")
        self.second = self.root / (self.label + "-attempt-2")

    def collect(self, *samples):
        """Use the normal msOpProf table copying and archival path, replacing only the device process."""
        def launch(root, label, argv):
            self.assertEqual((label, argv[0]), (self.label, "msopprof"))
            self.assertEqual("--warm-up=10" in argv, "query_schedule" in self.design)
            attempt = process.call_count
            sample = samples[attempt - 1]
            save(root / "launch-v0.json", dict(version=0, inputs="fixture"))
            (root / f"{label}.log").write_text(str(attempt), encoding="utf-8")
            folder = Path(argv[argv.index("--output") + 1])
            mix_profile(folder, self.design["variants"][0])
            if sample == "clean":
                return
            if sample in ("cube", "wrong_kernel"):
                table, old, new = ("PipeUtilization", "cube0,10,7,", "cube0,10,0,") if sample == "cube" else (
                    "OpBasicInfo", "_kernel", "_other")
                path = folder / f"{table}.csv"
                path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
                return
            # A sample number selects the block with a 128 B residual.
            schedule = self.design.get("query_schedule")
            path = folder / "Memory.csv"
            lines = path.read_text(encoding="utf-8").splitlines()
            lines[0] += ",read_main_memory_datas(KB),write_main_memory_datas(KB),aic_total_cycles"
            for j in range(1, len(lines)):
                row = lines[j].split(",")
                if row[1] == "cube0":
                    if schedule:
                        row[2] = str(288 * schedule["tiles_by_block"][int(row[0])])
                    if int(row[0]) == (0 if sample in ("unpaired", "double") else sample):
                        row[3] = "0.25" if sample == "double" else "0.125"
                        if sample != "unpaired":
                            row[2] = str(float(row[2]) + float(row[3]))
                    lines[j] = ",".join(row + row[2:4] + [str(attempt)])
                else:
                    lines[j] += ",NA,NA,NA"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        with patch.object(pipeline, "launch", side_effect=launch) as process, redirect_stdout(io.StringIO()):
            try:
                return pipeline.collect_profile(self.root, self.design, 0)
            finally:
                self.assertEqual(process.call_count, len(samples))

    def test_stop_on_first_good_capture_and_verify_all_earlier_evidence(self):
        report = self.collect("cube", "unpaired", "clean")
        self.assertIsNone(report["issue"])
        self.assertEqual(report, pipeline.diagnostic(self.design, self.root, 0))
        self.assertEqual(report, read_case(self.last / "diagnosis.json"))
        self.assertEqual(report["first_attempt"], signature(read_case(self.first / "diagnosis.json")))
        self.assertEqual(len(report["prior_attempts"]), 2)
        for index, folder in enumerate((self.first, self.second)):
            self.assertEqual((folder / "profile.log").read_text(encoding="utf-8"), str(index + 1))
            self.assertEqual(report["prior_attempts"][index]["diagnosis"],
                             signature(read_case(folder / "diagnosis.json")))
            for name, keys, value in (("launch.json", ("inputs",), "altered"),
                                      ("diagnosis.json", ("issue",), "changed"),
                                      ("Memory.csv", (), b"altered\n")):
                with self.subTest(folder=folder, file=name), changed(folder / name, *keys, value=value), \
                        self.assertRaises(ValueError):
                    pipeline.diagnostic(self.design, self.root, 0)
        with changed(self.second / "profile.log", value=b"changed"):
            self.assertNotEqual(pipeline.diagnostic(self.design, self.root, 0), report)
        self.first.rename(self.root / "removed")
        with self.assertRaises(ValueError):
            pipeline.diagnostic(self.design, self.root, 0)

    def test_four_invalid_captures_are_retained_but_cannot_drive_search(self):
        with self.assertRaisesRegex(ValueError, "4 次"):
            self.collect("unpaired", "cube", "cube", "unpaired")
        failure = read_case(self.root / "failure.json")
        self.assertEqual((failure["code"], failure["action"], failure["stage"]),
                         ("MIX_PROFILE", "stop", self.label))
        self.assertEqual(len(failure["attempts"]), 4)
        for row in failure["attempts"]:
            self.assertEqual(row["digest"], signature(read_case(self.root / row["record"])))
        report = read_case(self.last / "diagnosis.json")
        self.assertEqual(pipeline.diagnostic(self.design, self.root, 0), report)
        self.assertTrue(report["issue"])
        self.assertIsNone(report["experiment"])
        self.assertEqual(len(report["prior_attempts"]), 3)
        (self.root / (self.label + "-attempt-4")).mkdir()
        with self.assertRaises(ValueError):
            pipeline.diagnostic(self.design, self.root, 0)

    def test_invalid_capture_interrupts_residual_confirmation(self):
        report = self.collect(0, "cube", 0, 0)
        self.assertIsNone(report["issue"])
        self.assertEqual(report["metrics"]["residual_blocks"], [0])
        self.assertEqual(len(report["prior_attempts"]), 3)
        self.assertEqual(pipeline.diagnostic(self.design, self.root, 0), report)

    def test_different_residual_blocks_start_a_new_pair(self):
        report = self.collect(0, 1, 1)
        self.assertIsNone(report["issue"])
        self.assertEqual(report["metrics"]["residual_blocks"], [1])

    def test_uneven_loads_require_the_same_increment_in_adjacent_captures(self):
        self.design["query_schedule"] = dict(tiles=29, blocks=28, tiles_by_block=[1] * 27 + [2])
        self.design["variants"][0]["gm_to_l1_bytes"] = 29 * 288 * 1024
        report = self.collect(0, "double", "double")
        self.assertEqual(report["metrics"]["residual_bytes_per_block"], 256)
        self.assertEqual(report["metrics"]["residual_blocks"], [0])
        self.assertIn("128 B", read_case(self.first / "diagnosis.json")["issue"])
        self.assertIn("256 B", read_case(self.second / "diagnosis.json")["issue"])
        self.assertIsNone(report["issue"])
        self.assertEqual(pipeline.diagnostic(self.design, self.root, 0), report)

    def test_clean_first_capture_is_not_retried(self):
        self.assertNotIn("first_attempt", self.collect("clean"))
        self.assertFalse(self.first.exists())

    def test_wrong_kernel_is_not_a_retryable_counter_error(self):
        with self.assertRaisesRegex(ValueError, "内核"):
            self.collect("wrong_kernel")
        self.assertFalse(self.first.exists())
