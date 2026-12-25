"""Offline FlashAttention planning and replay across several query lengths."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from ascend950_agent.judge import read_case
from ascend950_agent.tests.test_tl_frontier import invoke
from ascend950_agent.tests.test_tl_policy import EXAMPLES
from ascend950_agent.tests.test_tl_replay import changed
from ascend950_agent.tl import plan, sweep


class SweepTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "results"
        self.source = self.root / "attention.py"
        self.spec = self.root / "attention.json"
        for path in (self.source, self.spec):
            path.write_bytes((EXAMPLES / path.name).read_bytes())
        self.command = ("sweep", self.source, "--spec", self.spec, "--query-rows")
        blocked = patch("subprocess.run", side_effect=AssertionError("offline only"))
        blocked.start()
        self.addCleanup(blocked.stop)

    def test_cli_exports_reproducible_specs_for_uniform_and_uneven_grids(self):
        sizes = [3584, 3712, 3968, 4096]
        original = self.spec.read_bytes()
        data = json.loads(invoke(*self.command, *sizes, "--out", self.out))
        self.assertEqual(self.spec.read_bytes(), original)
        self.assertEqual(data, read_case(self.out / "sweep.json"))
        self.assertEqual(data, json.loads(invoke(*self.command, *sizes, "--verify", self.out)))
        self.assertEqual((data["aic"], data["n"]), (28, 512))
        self.assertEqual(data["source_spec_sha256"], plan.signature(read_case(self.spec)))
        self.assertEqual([(r["m"], r["tiles"], r["uniform_blocks"], r["blocks"],
                           r["uniform_rounds"], r["rounds"]) for r in data["rows"]],
                         [(3584, 28, 28, 28, 1, 1), (3712, 29, 1, 28, 29, 2),
                          (3968, 31, 1, 28, 31, 2), (4096, 32, 16, 16, 2, 2)])
        self.assertEqual([r["tiles_by_block"] for r in data["rows"]],
                         [[1] * 28, [1] * 27 + [2], [1] * 25 + [2] * 3, [2] * 16])
        markdown = (self.out / "report.md").read_text(encoding="utf-8")
        for m, row in zip(sizes, data["rows"]):
            path = self.out / f"m{m}.json"
            self.assertIn(f"]({path.name})", markdown)
            expected = read_case(self.spec)
            expected["inputs"]["q"]["shape"][0] = m
            self.assertEqual(read_case(path), expected)
            self.assertEqual(row["spec_sha256"], plan.signature(expected))
            self.assertEqual(row["plan_sha256"], plan.signature(plan.load(self.source, path)))

    def test_resolve_query_by_golden_argument_and_retain_experiment(self):
        text = self.source.read_text(encoding="utf-8-sig").replace("q,", "query,").replace("q.", "query.")
        self.source.write_text(text, encoding="utf-8")
        data = dict(read_case(self.spec), experiment="attention_alpha")
        data["inputs"] = {"query" if k == "q" else k: v for k, v in data["inputs"].items()}
        renamed = self.root / "renamed.json"
        plan.save(renamed, data)
        sweep.analyze(self.source, renamed, [3712], out=self.out)
        data["inputs"]["query"]["shape"][0] = 3712
        self.assertEqual(read_case(self.out / "m3712.json"), data)

    def test_reject_tampering_changed_inputs_or_unexpected_set(self):
        sizes = [3712, 3968]
        sweep.analyze(self.source, self.spec, sizes, out=self.out)
        altered = self.source.read_bytes().replace(b"0.08838834764831845", b"0.125")
        for path, keys, value in (
            (self.out / "sweep.json", ("rows", 0, "rounds"), 1),
            (self.out / "m3968.json", ("inputs", "k", "shape", 0), 256),
            (self.out / "report.md", (), b"changed"),
            (self.source, (), altered),
            (self.spec, ("inputs", "q", "shape", 0), 4096),
        ):
            with self.subTest(path=path.name), changed(path, *keys, value=value), self.assertRaises(ValueError):
                sweep.analyze(self.source, self.spec, sizes, verify=self.out)
        with self.assertRaises(ValueError):
            sweep.analyze(self.source, self.spec, sizes[::-1], verify=self.out)
        plan.save(self.out / "m128.json", {})
        with self.assertRaises(ValueError):
            sweep.analyze(self.source, self.spec, sizes, verify=self.out)

    def test_validate_all_sizes_and_attention_constraints_before_writing(self):
        for sizes in ([], [3712, 3712], [0], [-128], [127], [16512], [128.0], [True], [128, "256"]):
            with self.subTest(sizes=sizes), self.assertRaises(ValueError):
                sweep.analyze(self.source, self.spec, sizes, out=self.out)
            self.assertFalse(self.out.exists())
        # The second length passes alignment but M*N exceeds the supported limit.
        data = read_case(self.spec)
        for key in ("k", "v"):
            data["inputs"][key]["shape"][0] = 4096
        wide = self.root / "wide.json"
        plan.save(wide, data)
        with self.assertRaises(ValueError):
            sweep.analyze(self.source, wide, [4096, 4224], out=self.out)
        self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, "FlashAttention"):
            sweep.analyze(EXAMPLES / "softmax.py", EXAMPLES / "softmax.json", [128], out=self.out)
        self.assertFalse(self.out.exists())

    def test_protect_preexisting_directory_and_require_one_cli_destination(self):
        self.out.mkdir()
        existing = self.out / "report.md"
        existing.write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            sweep.analyze(self.source, self.spec, [3712], out=self.out)
        with self.assertRaises(ValueError):
            sweep.analyze(self.source, self.spec, [3712], out=self.out, verify=self.out)
        for args in ((), ("--out", self.out, "--verify", self.out), ("--verify", self.out)):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                invoke(*self.command, 3712, *args)
            self.assertEqual(error.exception.code, 2)
        self.assertEqual(list(self.out.iterdir()), [existing])
        self.assertEqual(existing.read_bytes(), b"original")
