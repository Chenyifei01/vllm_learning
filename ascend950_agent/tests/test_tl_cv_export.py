"""Test standalone MatMul + ReLU exports without a TileLang compiler or NPU."""

import io
import math
import os
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ascend950_agent.tl.export import _test, _wrapper


SHAPES = [(64, 16), (16, 128)]


class MatmulReluExportTests(unittest.TestCase):
    def test_wrapper_checks_inputs_and_allocates_distinct_fp32_output(self):
        tensors = [dict(io="read", shape=list(s), dtype="fp16") for s in SHAPES]
        tensors.append(dict(io="write", shape=[64, 128], dtype="fp32"))
        d = dict(kind="matmul_relu", m=64, k=16, n=128, tensors=tensors, target=dict(soc="Ascend950DT"),
                 variants=[dict(source="def build(): return kernel\n")])
        script = _wrapper(d, 0, "pto")
        self.assertNotIn("ascend950_agent", script)
        npu = SimpleNamespace(type="npu", index=0)

        def tensor(shape, dtype="float16", device=npu, contiguous=True):
            return SimpleNamespace(shape=shape, device=device, dtype=dtype,
                                   is_contiguous=lambda: contiguous, view=Mock(return_value=math.prod(shape)))

        torch = SimpleNamespace(float16="float16", float32="float32", empty=tensor, no_grad=lambda: lambda f: f,
                                npu=SimpleNamespace(device_count=lambda: 1, get_device_name=lambda _: "Ascend950DT"))
        kernel = Mock()
        ns = dict(kernel=kernel)
        with patch.dict(sys.modules, torch=torch, torch_npu=SimpleNamespace()):
            exec(compile(script, "solution.py", "exec"), ns)
        self.assertEqual(ns["SHAPES"], SHAPES)
        run = ns["run"]
        x, w = map(tensor, SHAPES)
        for args in ((x,), (w, x), (tensor(SHAPES[0], "float32"), w), (x, tensor(SHAPES[1], "float32")),
                     (x, tensor(SHAPES[1], contiguous=False)),
                     (tensor(SHAPES[0], device=SimpleNamespace(type="cpu", index=0)), w)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                run(*args)
        with patch.dict(os.environ, TILELANG_DEFAULT_TARGET="ascend"), self.assertRaises(RuntimeError):
            run(x, w)
        kernel.assert_not_called()
        with patch.dict(os.environ, TILELANG_DEFAULT_TARGET="pto"):
            out = run(x, w)
        self.assertEqual((out.shape, out.dtype, out.device), ((64, 128), "float32", npu))
        for t in (x, w, out):
            t.view.assert_called_with(-1)
        kernel.assert_called_once_with(64 * 16, 16 * 128, 64 * 128)

    @unittest.skipUnless(find_spec("torch"), "requires CPU Torch")
    def test_standalone_reference_on_cpu(self):
        import torch

        def exercise(mutate=None, *, pre=False):
            text = _test(dict(kind="matmul_relu", pre_relu=pre))
            self.assertNotIn("ascend950_agent", text)
            # Keep the generated checks intact, omitting the NPU setup and transfers.
            text = text.replace("import torch_npu", "").replace("from solution import SHAPES, run", "")
            text = text.replace("torch.npu.set_device(0)", "").replace(".npu()", "")
            script = compile(text, "test_solution.py", "exec")
            shapes = [(64, 128), (128, 128)] if pre else SHAPES
            batches = []

            def run(x, w):
                batches.append((x, w))
                left = torch.relu(x) if pre else x
                y = torch.relu(left.float() @ w.float())
                return mutate(len(batches), x, w, y) if mutate else y

            output = io.StringIO()
            with redirect_stdout(output), torch.random.fork_rng(devices=[]):
                exec(script, dict(SHAPES=shapes, run=run))
            self.assertEqual(output.getvalue(), "PASS (64, 128)\n")
            return batches

        exact, random = exercise()
        for batch in (exact, random):
            for t, shape in zip(batch, SHAPES):
                self.assertEqual((tuple(t.shape), t.dtype, t.is_contiguous()), (shape, torch.float16, True))
        self.assertTrue(torch.equal(exact[0] * 128, (exact[0] * 128).round()))
        self.assertFalse(torch.equal(random[0] * 128, (random[0] * 128).round()))
        with self.assertRaises(AssertionError):
            exercise(lambda i, x, w, y: y + 1e-8 if i == 1 else y)
        for bad in (lambda y: y.half(), lambda y: y.flatten(), lambda y: y.fill_(-1e-9),
                    lambda y: y.fill_(float("nan")), lambda y: y.fill_(float("inf"))):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                exercise(lambda i, x, w, y: bad(y) if i == 2 else y)

        def shifted(scale):
            def shift(i, x, w, y):
                if i == 1:
                    return y
                bound = x.shape[1] * 2**-24 * (x.double().abs() @ w.double().abs())
                return (torch.relu(x.double() @ w.double()) + scale * bound).float()
            return shift

        exercise(shifted(0.5))
        with self.assertRaisesRegex(AssertionError, "accumulation bound"):
            exercise(shifted(2))

        for x, w in exercise(pre=True):
            self.assertTrue((x < 0).any() and (w < 0).any())
        for batch in (1, 2):
            with self.subTest(batch=batch), self.assertRaises(AssertionError):
                exercise(lambda i, x, w, y: torch.relu(x.float() @ w.float()) if i == batch else y, pre=True)
