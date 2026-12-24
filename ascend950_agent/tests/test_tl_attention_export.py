"""Run the standalone attention checks without TileLang or an NPU."""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ascend950_agent.tl.attention import _candidate
from ascend950_agent.tl.export import _test, _wrapper, deliver, verify_export
from ascend950_agent.tl.plan import ATTENTION_ATOL, ATTENTION_RTOL, save


SHAPES = [(256, 128), (384, 128), (384, 128)]


def design_for(variants):
    tensors = [dict(io="read", shape=list(s), dtype="fp16") for s in SHAPES]
    tensors.append(dict(io="write", shape=[256, 128], dtype="fp32"))
    return dict(kind="attention", m=256, n=384, scale=0.125, tensors=tensors, variants=variants,
                target=dict(soc="Ascend950DT", aic=2, aiv=4, ub_budget_bytes=192 * 1024),
                query=dict(operator="FlashAttention"))


class AttentionExportTests(unittest.TestCase):
    def test_report_reconstructs_two_rounds_and_distinguishes_plans_from_counters(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            design = design_for([])
            configs = [(64, 1, False, False), (128, 1, True, False), (128, 2, True, True)]
            design["variants"] = [_candidate(design, i, *config) for i, config in enumerate(configs)]
            judge = dict(context_id="fixture", timing_us=dict(median=9), bound_status="NO_BOUND",
                         search_action="CONTINUE_SEARCH", advice="", trials=[])
            search = dict(trials=[dict(build="fixture/v0", pairs_us=[[9, 10]])])
            result = dict(version=2, complete=False, judge=judge, rounds=[],
                          case=dict(context=dict(backend="pto"), search=search))
            routes = dict(run_l1_tile=2, mte_l0c_ub=2, mte_ub_l1=2, mte_l0c_gm=0)
            entries = {str(i): dict(status="pass") for i in range(3)}
            entries["2"].update(artifact=dict(routes=routes),
                                checks=[dict(max_abs=x, max_rel=y) for x, y in
                                        ((1e-5, 0.01), (0.00027, None), (1e-5, 0.01))])
            save(root / "checks.json", dict(entries=entries))
            save(root / "refinement.json", dict(basis="aic_cube_mean_us", value=7, added=[dict(id=1)]))
            save(root / "feedback.json", dict(winner=1, basis="aiv_vec_mean_us", value=8, added=[dict(id=2)]))
            for i in range(3):
                profile = root / f"profile-v{i}"
                profile.mkdir()
                metrics = dict(gm_to_l1_kb=448, l0c_to_gm_kb=0, aic_cube_mean_us=7, aic_fixpipe_mean_us=2,
                               aiv_vec_mean_us=8)
                if i != 1:
                    metrics.update(gm_to_ub_kb=0, ub_to_gm_kb=128)
                save(profile / "diagnosis.json", dict(basic=dict(task_duration_us=11 + i), issue=None,
                                                      metrics=metrics))

            dest = deliver(root, design, result)
            test = (dest / "test_solution.py").read_text(encoding="utf-8")
            self.assertIn(f"atol={ATTENTION_ATOL!r}, rtol={ATTENTION_RTOL!r}", test)
            path = root / "report.md"
            report = path.read_text(encoding="utf-8")
            for fragment in ("|v0|aic_cube_mean_us|7|v1|", "|v1|aiv_vec_mean_us|8|v2|",
                             "v1 的 GM → UB 计数缺失", "v2 的 GM → UB 计数为 0.00 KB",
                             "2 处 L0C → UB、2 处 UB → L1、0 处 L0C → GM", "流水级数是源码请求",
                             "|128×64|2|1|vsub + vexp|除法|", "|128×128|2|2|vexpdif|乘倒数|148480|196608|196608|",
                             "|v2|458752|0|786432|196608|131072|", "最大绝对误差为 0.00027",
                             "最大相对误差未定义", f"{ATTENTION_ATOL:g} + {ATTENTION_RTOL:g} × |参考值|"):
                self.assertIn(fragment, report)
            (root / "smoke.log").write_text("PASS (256, 128)\n", encoding="utf-8")
            save(root / "verified.json", dict(version=2, directory=dest.name, context_id="fixture"))
            verify_export(root, design, result)
            path.write_text(report.replace("0.00027", "0"), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_export(root, design, result)

    def test_wrapper_preserves_qkv_order_and_flat_output(self):
        shapes = SHAPES
        design = design_for([dict(source="def build(): return kernel\n")])
        script = _wrapper(design, 0, "pto")
        self.assertNotIn("ascend950_agent", script)
        npu = SimpleNamespace(type="npu", index=0)

        def tensor(shape, dtype="float16", device=npu, contiguous=True):
            return SimpleNamespace(shape=shape, dtype=dtype, device=device, is_contiguous=lambda: contiguous,
                                   view=Mock(return_value=object()))

        torch = SimpleNamespace(float16="float16", float32="float32", empty=tensor, no_grad=lambda: lambda f: f,
                                npu=SimpleNamespace(device_count=lambda: 1, get_device_name=lambda _: "Ascend950DT"))
        kernel = Mock()
        ns = dict(kernel=kernel)
        with patch.dict(sys.modules, torch=torch, torch_npu=SimpleNamespace()):
            exec(compile(script, "solution.py", "exec"), ns)
        self.assertEqual(ns["SHAPES"], shapes)
        run = ns["run"]
        q, k, v = map(tensor, shapes)
        for args in ((q, k), (k, q, v), (tensor(shapes[0], "float32"), k, v),
                     (q, tensor(shapes[1], contiguous=False), v),
                     (q, k, tensor(shapes[2], device=SimpleNamespace(type="npu", index=1)))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                run(*args)
        with patch.dict(os.environ, TILELANG_DEFAULT_TARGET="ascend"), self.assertRaises(RuntimeError):
            run(q, k, v)
        kernel.assert_not_called()
        with patch.dict(os.environ, TILELANG_DEFAULT_TARGET="pto"):
            out = run(q, k, v)
        self.assertEqual((out.shape, out.dtype, out.device), ((256, 128), "float32", npu))
        for t in (q, k, v, out):
            t.view.assert_called_once_with(-1)
        kernel.assert_called_once_with(*(t.view.return_value for t in (q, k, v, out)))

    @unittest.skipUnless(find_spec("torch"), "requires CPU Torch")
    def test_fp64_reference_against_online_fp16_numerator(self):
        import torch

        def exercise(n, scale, corrupt=None):
            shapes = [(256, 128), (n, 128), (n, 128)]
            text = _test(dict(kind="attention", m=256, n=n, scale=scale))
            self.assertNotIn("ascend950_agent", text)
            # Keep all checks intact, omitting just the NPU setup and transfers.
            text = text.replace("import torch_npu", "").replace("from solution import SHAPES, run", "")
            text = text.replace("torch.npu.set_device(0)", "").replace(".npu()", "")
            batches = []

            def run(q, k, v):
                batches.append((q, k, v))
                maximum = torch.full((q.shape[0], 1), -torch.inf)
                denominator = torch.zeros_like(maximum)
                numerator = torch.zeros_like(q, dtype=torch.float32)
                for keys, values in zip(k.split(128), v.split(128)):
                    scores = (q.float() @ keys.float().T) * scale
                    updated = torch.maximum(maximum, scores.amax(-1, keepdim=True))
                    alpha = (maximum - updated).exp()
                    weights = (scores - updated).exp()
                    denominator = denominator * alpha + weights.sum(-1, keepdim=True)
                    numerator = numerator * alpha + weights.half().float() @ values.float()
                    maximum = updated
                result = numerator / denominator
                return corrupt(len(batches), result) if corrupt else result

            output = io.StringIO()
            with (redirect_stdout(output), torch.random.fork_rng(devices=[]),
                  patch.object(torch, "softmax", wraps=torch.softmax) as softmax):
                exec(compile(text, "test_solution.py", "exec"), dict(SHAPES=shapes, run=run))
            self.assertEqual(output.getvalue(), "PASS (256, 128)\n")
            self.assertEqual(softmax.call_count, 4)
            for call in softmax.call_args_list:
                scores = call.args[0]
                self.assertEqual((scores.shape, scores.dtype, scores.device.type), ((128, n), torch.float64, "cpu"))
            first, second = batches
            for a, b, shape in zip(first, second, shapes):
                self.assertFalse(torch.equal(a, b))
                for x in (a, b):
                    self.assertEqual((x.shape, x.dtype, x.is_contiguous()), (shape, torch.float16, True))
            q, k, _ = second
            scores = (q[:4].double() @ k.double().T) * scale
            self.assertEqual(scores[0].unique().numel(), 1)
            self.assertEqual(scores[1:3].argmax(-1).tolist(), [0, n - 1])
            self.assertGreater(scores[1:, :].amax(-1).min().item(), 100)
            peaks = torch.where(scores[3] == scores[3].max())[0].tolist()
            self.assertEqual(peaks, [127, 128] if n > 128 else [0, 127])

        exercise(128, 0.125)
        exercise(256, 0.08838834764831843)
        exercise(384, 0.08838834764831845)
        for bad in (lambda y: y.flatten(), lambda y: y.half(), lambda y: y.fill_(torch.nan),
                    lambda y: y.fill_(torch.inf), lambda y: y.roll(1, dims=-1)):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                exercise(384, 0.125, lambda i, y: bad(y) if i == 2 else y)

        def corrupt_last_row(i, y):
            if i == 1:
                y[-1] += 0.1
            return y

        with self.assertRaises(AssertionError):
            exercise(384, 0.125, corrupt_last_row)
