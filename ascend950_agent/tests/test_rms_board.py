"""Offline hardware protocol tests. Synthetic samples exist only in a temp directory."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ascend950_agent.rmsnorm import board
from ascend950_agent.rmsnorm.replay import replay
from ascend950_agent.rmsnorm.simulator import trace_stats


def emulate(s, command, label):
    if label == "build":
        (s.work / "rms950").write_bytes(b"unit test")
        return ""
    fields = (s.work / "jobs.txt").read_text().splitlines()
    rows, count = map(int, fields[0].split())
    lines = ["DEVICE 3510 2 Ascend950DT"]
    for j, job in enumerate(fields[1:]):
        v, n, warmup = map(int, job.split())
        if not n:
            s.expected.astype(np.float32).tofile(s.work / f"y{v}.bin")
        else:
            assert warmup == 4
            us = [50, 45, 41, 32, 40, 43, 42, 44, 46][v]
            lines.append(f"BATCH {j} {v} {n} {us * n / 1000}")
        if command[0] == "msopprof":
            folder = s.work / label / "launch"
            folder.mkdir(parents=True)
            tables = {
                "OpBasicInfo": "Op Name,Block Dim,Task Duration(us)\nrms_norm,2,999\n",
                "PipeUtilization": "block_id,aiv_vec_time(us),aiv_scalar_time(us),"
                                   "aiv_mte2_time(us),aiv_mte3_time(us)\n0,3,1,4,1\n1,3,1,4,1\n",
                "L2Cache": "block_id,aiv_read_hit_rate(%)\n0,7\n1,8\n",
                "Memory": "block_id,GM_to_UB_datas(KB)\n0,96\n1,96\n",
            }
            for name, data in tables.items():
                (folder / (name + ".csv")).write_text(data, encoding="utf-8")
    lines.append(f"DONE {rows} {min(rows, 2)} {count}")
    output = "\n".join(lines)
    (s.out / f"{label}.log").write_text(output, encoding="utf-8")
    return output


class BoardTests(unittest.TestCase):
    def test_simulator_union_avoids_double_counting(self):
        def event(pid, start, duration, **args):
            return dict(pid=pid, ph="X", ts=start, dur=duration, args=dict(detail=json.dumps(args)))

        events = [event(60, 0, 10, processed_bytes=16384),
                  event(70, 8, 12, processed_bytes=16384),
                  event(0, 2, 5, instr_type="RVECEX"), event(0, 4, 8, instr_type="RVECLD"),
                  event(0, 1, 13, instr_type="PUSHQ")]
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "trace.json"
            file.write_text(json.dumps(dict(traceEvents=events)))
            stats = trace_stats(file)
            self.assertEqual(stats["gm_to_ub_bytes"], 16384)
            self.assertEqual(stats["dma_fraction_overlapped_by_vector"], 0.5)
            file.write_text(json.dumps(dict(traceEvents=events[:2])))
            with self.assertRaises(ValueError):
                trace_stats(file)

    def test_parse(self):
        jobs = [(2, 0, 0), (4, 32, 4)]
        msg = "BATCH 1 4 32 0.5\nDONE 33 33 2\n"
        self.assertEqual(board.parse(msg, 33, jobs, 56), [15.625])
        for bad in ("", msg * 2, msg.replace("0.5", "inf"), msg.replace("0.5", "0"),
                    msg.replace("4 32", "2 32"), msg.replace("33 33", "33 56")):
            with self.assertRaises(ValueError):
                board.parse(bad, 33, jobs, 56)

    @patch("ascend950_agent.rmsnorm.board.shutil.which", return_value="fixture")
    @patch.object(board.Session, "command", emulate)
    def test_replay_from_raw_records(self, _which):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "test"
            args = SimpleNamespace(device="test-fixture", frequency="fixture", soc="Ascend950DT",
                                   rows=9, batches=24, seed=123, out=out)
            result = board.collect(args)
            self.assertEqual(result, replay(out))
            case = result["cases"][0]
            self.assertTrue(case["context"]["build"].endswith("/v3"))
            self.assertEqual(case["timing_us"]["median"], 32)
            self.assertEqual(case["search_action"], "STOP_SEARCH")
            self.assertFalse(case["eligible_near_bound"])
            with self.assertRaises(FileExistsError):
                board.collect(args)
            for path, old, new in (("holdout.log", "1.024", "0.5"),
                                   ("profile-v0/Memory.csv", "0,96", "0,32"),
                                   ("single.json", '"mismatches": 0', '"mismatches": 2'),
                                   ("frozen.json", "test-fixture", "another-device")):
                file = out / path
                text = file.read_text(encoding="utf-8")
                self.assertIn(old, text)
                file.write_text(text.replace(old, new, 1), encoding="utf-8")
                with self.assertRaises(ValueError):
                    replay(out)
                file.write_text(text, encoding="utf-8")
