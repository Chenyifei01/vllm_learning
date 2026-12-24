"""Smoke-test the standalone Softmax delivery without compiling a kernel."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path

from ascend950_agent.tl.export import _test, deliver, verify_export
from ascend950_agent.tl.plan import save


class SoftmaxExportTests(unittest.TestCase):
    def test_standalone_delivery_and_reconstruction(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shape = [7, 65]
            variant = dict(source="def build(): pass\n", mode="fixture", blocks=1, tile=1, stages=1)
            design = dict(kind="softmax", target=dict(soc="Ascend950DT"), query=dict(operator="Softmax"),
                          tensors=[dict(io="read", shape=shape), dict(io="write", shape=shape)],
                          variants=[variant])
            judge = dict(context_id="fixture", timing_us=dict(median=1), bound_status="NO_BOUND",
                         search_action="CONTINUE_SEARCH", advice="", trials=[])
            result = dict(version=0, complete=False, judge=judge, rounds=[],
                          case=dict(context=dict(backend="ascend")))
            (root / "profile-v0").mkdir()
            save(root / "profile-v0" / "diagnosis.json",
                 dict(basic=dict(task_duration_us=1), issue=None, experiment=None,
                      metrics=dict(aiv_vec_mean_us=1.1, aiv_mte2_mean_us=0.9, gm_to_ub_kb=2.0)))
            save(root / "checks.json", dict(entries={"0": dict(status="pass")}))
            dest = deliver(root, design, result)
            self.assertIn("1.1000 和 0.9000", (root / "report.md").read_text(encoding="utf8"))
            self.assertIn("SHAPES = [(7, 65)]", (dest / "solution.py").read_text(encoding="utf-8"))
            test = dest / "test_solution.py"
            script = test.read_text(encoding="utf-8")
            self.assertIn("torch.softmax(x.double(), dim=-1)", script)
            self.assertNotIn("ascend950_agent", script)
            (root / "smoke.log").write_text("PASS (7, 65)\n", encoding="utf-8")
            save(root / "verified.json", dict(version=0, directory=dest.name, context_id="fixture"))
            verify_export(root, design, result)
            test.write_text(script.replace("x.double()", "x"), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_export(root, design, result)

    @unittest.skipUnless(find_spec("torch"), "requires CPU Torch")
    def test_torch_reference_and_independent_probability_guards(self):
        import torch

        # Exercise the exported calculations on CPU, omitting just the device setup and transfer.
        source = _test(dict(kind="softmax")).replace("import torch_npu", "")
        source = source.replace("from solution import SHAPES, run", "").replace("torch.npu.set_device(0)", "")
        script = compile(source.replace("x.npu()", "x"), "test_solution.py", "exec")

        def run(x):
            return torch.softmax(x, dim=-1)

        def execute(shape, kernel=run):
            output = io.StringIO()
            ns = dict(SHAPES=[shape], run=kernel)
            with redirect_stdout(output):
                exec(script, ns)
            self.assertEqual(output.getvalue(), f"PASS {shape}\n")
            return ns

        with torch.random.fork_rng(devices=[]):
            execute((1, 1))
            ns = execute((7, 65))
            x, y = ns["x"], ns["expected"]
            self.assertEqual(y.dtype, torch.float64)
            self.assertTrue((x[0] < 0).all())
            self.assertEqual(x[0].argmax().item(), 64)
            self.assertEqual(torch.unique(x[1]).numel(), 1)
            self.assertEqual(y[2, -1].item(), 1)
            self.assertEqual(y[3, [0, -1]].tolist(), [0.5, 0.5])

            def corrupt(row, col, value):
                def kernel(x):
                    output = run(x)
                    output[row, col] = value
                    return output
                return kernel

            for value in (float("nan"), float("inf"), -1e-7, 1 + 1e-7):
                with self.subTest(value=value), self.assertRaisesRegex(AssertionError, "finite"):
                    execute((7, 65), corrupt(2, -1 if value > 1 else 0, value))
            with self.assertRaisesRegex(AssertionError, "row sum"):
                execute((7, 65), lambda x: run(x) * (1 - 1.1e-5))
            with self.assertRaises(AssertionError):
                execute((7, 65), lambda x: run(x).roll(1, dims=-1))
