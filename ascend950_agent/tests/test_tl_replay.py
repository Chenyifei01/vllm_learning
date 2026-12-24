"""Replay synthetic captures in a temporary directory. No generated kernel is run."""

import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from ascend950_agent.judge import read_case
from ascend950_agent.offline.agent import sha
from ascend950_agent.tl.debug import diagnose, mismatch
from ascend950_agent.tl.export import deliver, verify_export
from ascend950_agent.tl.pipeline import diagnostic
from ascend950_agent.tl.plan import ATOL, RTOL, dataset, make, save, signature, write
from ascend950_agent.tl.policy import confirmation, queue
from ascend950_agent.tl.replay import replay


def profile(root, design, i):
    folder = root / f"profile-v{i}"
    folder.mkdir()
    kernel = design["variants"][i]["symbol"] + "_kernel"
    for name, table in {
        "OpBasicInfo": f"Op Name,Block Dim,Task Duration(us)\n{kernel},1,999\n",
        "PipeUtilization": "block_id,aiv_mte2_time(us),aiv_vec_time(us)\n0,7,3\n",
        "Memory": "block_id,GM_to_UB_datas(KB)\n0,2\n",
        "L2Cache": "block_id,aiv_read_hit_rate(%)\n0,11\n",
    }.items():
        (folder / f"{name}.csv").write_text(table, encoding="utf-8")
    info = diagnostic(design, root, i)
    save(folder / "diagnosis.json", info)
    return info


def simulate(root, exclude=False):
    source = "def golden(x): return x * x\n"
    spec = dict(operator="FixtureSquare", inputs={"x": dict(shape=[8, 64], dtype="fp32")},
                target=dict(soc="Ascend950DT", aiv=1, ub_budget_bytes=8192))
    design = make(source, spec)
    write(root, design)
    (root / "golden.txt").write_bytes(source.encode())
    save(root / "spec.json", spec)
    meta = dict(runtime_soc="Ascend950DT_fixture", backend="ascend", aiv=1, arch=3510,
                torch="fixture", torch_npu="fixture", tilelang="fixture")
    cfg = dict(seed=41, batches=24, rounds=2, device="fixture", frequency="fixed",
               plan=signature(design), arch=meta["arch"], chip=meta["runtime_soc"], backend=meta["backend"])
    save(root / "config.json", cfg)
    settings = dict(cfg, order=queue(design["variants"], profile(root, design, 0)))
    save(root / "settings.json", settings)
    checks = []
    for seed in (cfg["seed"], cfg["seed"] + 1):
        (x,), expected, identity = dataset(design, seed)
        actual = x ** 2
        check = mismatch(actual, expected, ATOL, RTOL, [8, 64])
        checks.append(dict(check, dataset=identity, output=sha(actual), guards=True))
    entries = {}
    for i in settings["order"]:
        if exclude and i == 7:
            text = "TVMError: UB allocation exceeds limit"
            (root / "compile-v7.log").write_text(text, encoding="utf-8")
            entries["7"] = dict(status="compile_error", diagnosis=diagnose("compile", text))
            continue
        artifact = dict(source=design["variants"][i]["sha256"], lowered=signature(["fixture", i]),
                        target="ascend", executor="fixture")
        entry = dict(status="pass", artifact=artifact, checks=[*checks, checks[0]],
                     build=signature([meta, artifact]) + f"/v{i}")
        if exclude and i == 6:
            failed = dict(checks[0], passed=False, mismatches=1, first=[0, 1], max_abs=1.0)
            entry.update(status="precision_error", checks=[failed], diagnosis=diagnose("precision", "mismatches=1"))
        entries[str(i)] = entry
        save(root / f"check-v{i}.json", entry)
    save(root / "checks.json", dict(entries=entries, meta=meta))

    logs = {}
    def timing(label, groups, frozen=None):
        plan = dict(groups=groups, frozen=frozen)
        save(root / f"{label}.plan.json", plan)
        rows = [[v, 10.0 if v == 1 else 20.0] for group in groups for v in group]
        record = dict(plan, rows=rows)
        logs[label] = signature(record)
        save(root / f"{label}.json", record)
        return record

    result = confirmation(design, settings, meta, entries, timing)
    save(root / "timing-digests.json", logs)
    save(root / "result.json", result)
    winner = result["version"]
    save(root / "final.json", dict(version=winner, last=checks[0], result=checks[1]))
    if winner:
        profile(root, design, winner)
    for i in {0, winner}:
        entry = dict(entries[str(i)], checks=checks[:1])
        save(root / f"launch-v{i}.json", dict(meta=meta, entry=entry))
    return design, result


@contextmanager
def changed(path, *keys, value):
    """Replace one nested JSON field or an entire byte string for a single assertion."""
    original = path.read_bytes()
    try:
        if keys:
            data = obj = read_case(path)
            for key in keys[:-1]:
                obj = obj[key]
            obj[keys[-1]] = value
            value = json.dumps(data, allow_nan=False).encode()
        path.write_bytes(value)
        yield
    finally:
        path.write_bytes(original)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "run"
        blocked = patch("subprocess.run", side_effect=AssertionError("offline only"))
        blocked.start()
        self.addCleanup(blocked.stop)

    def export(self, exclude=False):
        design, result = simulate(self.root, exclude)
        self.assertEqual(replay(self.root), (design, result))
        dest = deliver(self.root, design, result)
        (self.root / "smoke.log").write_text("PASS (8, 64)\n", encoding="utf-8")
        save(self.root / "verified.json", dict(version=result["version"], directory=dest.name,
                                                context_id=result["judge"]["context_id"]))
        verify_export(self.root, design, result)
        return design, result, dest

    def test_winner_export_and_offline_replay(self):
        design, result, dest = self.export()
        self.assertEqual((dest.name, result["version"]), ("selected", 1))
        self.assertEqual(result["judge"]["search_action"], "STOP_SEARCH")
        self.assertEqual(result["judge"]["timing_us"]["median"], 10)
        self.assertEqual(result["judge"]["bound_status"], "NO_BOUND")
        self.assertEqual(len(result["judge"]["trials"]), len(design["variants"]) - 1)
        self.assertIn(design["variants"][1]["source"], (dest / "solution.py").read_text(encoding="utf-8"))
        self.assertIn("torch.testing.assert_close", (dest / "test_solution.py").read_text(encoding="utf-8"))
        self.assertIn("50.00%", (self.root / "report.md").read_text(encoding="utf-8"))
        self.assertEqual(replay(self.root), (design, result))

    def test_excluded_candidates_stay_out_of_timing(self):
        _, result, dest = self.export(exclude=True)
        self.assertEqual(dest.name, "candidate")
        self.assertFalse(result["complete"])
        self.assertEqual(set(result["valid"]), set(range(6)))
        with changed(self.root / "compile-v7.log", value=b"device error"), self.assertRaises(ValueError):
            replay(self.root)

    def test_reject_inconsistent_captures(self):
        simulate(self.root)
        for name, keys, value in (
            ("golden.txt", (), b"def golden(x): return x + x\n"),
            ("v0.py", (), b"raise AssertionError('never run')\n"),
            ("settings.json", ("order", 0), 1),
            ("profile-v1/Memory.csv", (), b"block_id,GM_to_UB_datas(KB)\n0,1\n"),
            ("profile-v0/diagnosis.json", ("basic", "task_duration_us"), 100),
            ("launch-v1.json", ("entry", "artifact", "source"), "0" * 64),
            ("checks.json", ("meta", "backend"), "pto"),
            ("confirm-0.plan.json", ("frozen", "context", "seed"), 123),
            ("confirm-0.json", ("rows", 0, 0), 99),
            ("confirm-0.json", ("rows", 0, 1), 91.5),
            ("screen-v1.json", ("rows", 1, 1), -1),
            ("screen-v1.json", ("rows", 0, 1), 28.0),
            ("final.json", ("version",), 0),
            ("result.json", ("version",), 0),
        ):
            with self.subTest(file=name, keys=keys), changed(self.root / name, *keys, value=value):
                with self.assertRaises(ValueError):
                    replay(self.root)
        # Even two agreeing copies must pass the original input and precision checks.
        for keys, value in ((("dataset", "inputs"), "a" * 64), (("guards",), False),
                            (("output",), "f" * 64), (("rtol",), 1)):
            with (self.subTest(keys=keys),
                  changed(self.root / "checks.json", "entries", "2", "checks", 1, *keys, value=value),
                  changed(self.root / "check-v2.json", "checks", 1, *keys, value=value),
                  self.assertRaises(ValueError)):
                replay(self.root)

    def test_reject_changed_delivery(self):
        design, result, dest = self.export()
        for path, keys, value in (
            (dest / "solution.py", (), b"pass\n"),
            (dest / "test_solution.py", (), b"pass\n"),
            (self.root / "smoke.log", (), b"FAILED\n"),
            (self.root / "smoke.log", (), b"NOT PASS (1,)\n"),
            (self.root / "report.md", (), b"changed"),
            (self.root / "verified.json", ("context_id",), "f" * 64),
            (self.root / "case.json", ("timing", "independent"), False),
            (self.root / "judge.json", ("search_action",), "STOP_NEAR_BOUND"),
        ):
            with self.subTest(file=path.name), changed(path, *keys, value=value), self.assertRaises(ValueError):
                verify_export(self.root, design, result)
