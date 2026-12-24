"""Run the direct and GM controls end to end using host storage and synthetic events."""

import copy
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ascend950_agent.judge import read_case
from ascend950_agent.offline.agent import sha
from ascend950_agent.tests.test_tl_cv_replay import simulate
from ascend950_agent.tests.test_tl_pto_routes import PRE, PRE_CV, SYMBOL, VC
from ascend950_agent.tests.test_tl_replay import changed
from ascend950_agent.tests.test_tl_softmax_replay import HostTensor
from ascend950_agent.tl import bridge, pipeline, runtime
from ascend950_agent.tl.export import deliver
from ascend950_agent.tl.plan import dataset, save


def experiment(root, folder, fault=None):
    """Keep the actual bridge execution, graph capture protocol and pair collector."""
    meta = read_case(root / "checks.json")["meta"]
    meta.pop("arch")
    workspaces = []
    recording = None
    last = None

    def empty(size, dtype, device):
        if device != "npu:0":
            raise AssertionError("Wrong workspace device")
        workspaces.append(np.empty(size, dtype=dtype).view(HostTensor))
        return workspaces[-1]

    @contextmanager
    def graph(g, stream):
        nonlocal recording
        recording = g
        try:
            yield
        finally:
            recording = None

    def compile_one(v, backend):
        via = v["via_gm"]
        source = {None: PRE, "cv": PRE_CV, "vc": VC}[via].replace(SYMBOL, v["symbol"])

        def kernel(x, w, *outputs):
            nonlocal last
            if recording is not None:
                # Model repeated identical launches with one write to the captured addresses.
                recording.replay = partial(kernel, x, w, *outputs)
                return
            last = via
            left = np.maximum(x.numpy().reshape(64, 128), 0)
            product = np.matmul(left, w.numpy().reshape(128, 128), dtype=np.float32)
            if via:
                scratch, out = outputs
                if not np.shares_memory(scratch, workspaces[v["id"] - 1]):
                    raise AssertionError("Graph lost its preallocated workspace")
                if via == "cv":
                    scratch[:] = product.ravel()  # Before the output ReLU.
                else:
                    scratch.reshape(2, 64, 128)[:] = left  # One copy per output column tile.
                if fault == (via, "value"):
                    scratch[-1] = 99
                if fault == (via, "guard"):
                    workspaces[v["id"] - 1][0] = 0
            else:
                out, = outputs
            out[:] = np.maximum(product, 0).ravel()

        kernel.get_kernel_source = lambda: source
        return kernel, dict(source=v["sha256"], lowered=sha(source.encode()), target=backend, executor="fixture")

    def event(enable_timing):
        us = {None: 10, "cv": 20, "vc": 8}
        return SimpleNamespace(record=lambda: None, synchronize=lambda: None,
                               elapsed_time=lambda _: us[last] * runtime.REPEATS / 1000)

    npu = SimpleNamespace(Stream=lambda: SimpleNamespace(synchronize=lambda: None), stream=nullcontext,
                          NPUGraph=SimpleNamespace, graph=graph, Event=event)
    torch = SimpleNamespace(npu=npu, float32=np.float32, float16=np.float16, empty=empty,
                            from_numpy=lambda x: x.view(HostTensor),
                            full=lambda *a, **kw: np.full(*a, **kw).view(HostTensor))
    with (patch.dict(sys.modules, torch=torch), patch.object(pipeline, "probe", return_value=meta["runtime_soc"]),
          patch.object(runtime, "environment", return_value=meta), patch.object(runtime, "compile_one", compile_one)):
        return bridge.experiment(root, folder), workspaces


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        blocked = patch("subprocess.run", side_effect=AssertionError("offline only"))
        blocked.start()
        cls.addClassCleanup(blocked.stop)
        cls.root, cls.folder = Path(temp.name) / "run", Path(temp.name) / "controls"
        winner = simulate(cls.root)
        cls.design, result = bridge.replay(cls.root)
        dest = deliver(cls.root, cls.design, result)
        (cls.root / "smoke.log").write_text("PASS (64, 128)\n", encoding="utf-8")
        save(cls.root / "verified.json", dict(version=winner, directory=dest.name,
                                              context_id=result["judge"]["context_id"]))
        cls.summary, cls.workspaces = experiment(cls.root, cls.folder)

    def test_two_scratch_layouts_and_final_graph_results(self):
        jobs = bridge.variants(self.design)
        self.assertEqual([j["via_gm"] for j in jobs], [None, "cv", "vc"])
        self.assertEqual([j["scratch"] for j in jobs], [0, 64 * 128, 2 * 64 * 128])
        self.assertEqual([(a.size, a.dtype) for a in self.workspaces],
                         [(64 * 128 + 128, np.float32), (2 * 64 * 128 + 128, np.float16)])
        records = read_case(self.folder / "final.json")
        self.assertNotIn("scratch", records[0]["checked"][0])
        for j, seed in enumerate((950, 951)):
            (x, w), expected, _ = dataset(self.design, seed)
            left = np.maximum(x.reshape(64, 128), 0)
            cv = left.astype(np.float32) @ w.reshape(128, 128).astype(np.float32)
            self.assertLess(cv.min(), 0)
            for i, ref in enumerate((cv.ravel(), np.tile(left.ravel(), 2)), start=1):
                self.assertEqual(records[i]["checked"][j]["scratch"], sha(ref))
                if j:
                    data = self.workspaces[i - 1]
                    np.testing.assert_array_equal(data[64:-64], ref)
                    self.assertTrue((data[:64] == 111).all() and (data[-64:] == 111).all())
            for record in records:
                self.assertEqual(record["final" if j else "graph"]["output"], sha(expected))

    def test_balanced_pairs_and_offline_reconstruction(self):
        with patch.object(bridge, "_execute", side_effect=AssertionError("offline replay launched kernels")):
            self.assertEqual(bridge.experiment(self.root, self.folder, offline=True), self.summary)
        pairs = read_case(self.folder / "pairs.json")
        self.assertEqual(Counter(map(tuple, pairs["groups"])),
                         {(0, 1): 12, (1, 0): 12, (0, 2): 12, (2, 0): 12})
        self.assertEqual(len(self.summary["results"]), 2)
        for item, via, us, gain in zip(self.summary["results"], ("cv", "vc"), (20, 8), (0.5, -0.25)):
            self.assertEqual((item["via_gm"], item["direct_us"], item["via_gm_us"]), (via, 10, us))
            self.assertEqual(item["extra_logical_bytes"], 65536)
            self.assertEqual(item["reduction"]["n"], 24)
            self.assertEqual(item["reduction"]["interval"], [gain, gain])

    def test_only_cv_control_for_plain_matmul_relu(self):
        design = dict(self.design, pre_relu=False)
        direct, cv = bridge.variants(design)
        self.assertEqual((direct["via_gm"], cv["via_gm"]), (None, "cv"))
        self.assertNotIn("T.dual_copy(positive, left)", direct["source"])
        inputs, _, _ = dataset(design, 950)
        scratch = bridge._scratch(design, cv, inputs).reshape(64, 128)
        # The sign of x[2] distinguishes this control from the pre-ReLU version.
        self.assertEqual(scratch[2, 2], 32.0)
        self.assertEqual(scratch[2, 1], -32.0)

    def test_vc_replication_is_per_row_tile_not_per_matrix(self):
        design = dict(self.design, m=128, n=192)
        _, _, vc = bridge.variants(design)
        x = np.arange(-64, 64, dtype=np.float16)[:, None].repeat(128, axis=1)
        actual = bridge._scratch(design, vc, [x, None])
        self.assertEqual(actual.size, vc["scratch"])
        tiles = actual.reshape(6, 64, 128)
        for i in range(3):
            np.testing.assert_array_equal(tiles[i], np.zeros_like(x[:64]))
            np.testing.assert_array_equal(tiles[i + 3], x[64:])

    def test_bad_workspace_is_rejected_before_timing(self):
        for via, fault in (("cv", "value"), ("vc", "value"), ("vc", "guard")):
            folder = self.root.parent / f"{via}-{fault}"
            with self.subTest(via=via, fault=fault), self.assertRaisesRegex(ValueError, "中间量|保护区"):
                experiment(self.root, folder, (via, fault))
            self.assertFalse((folder / "pairs.json").exists())

    def test_cross_run_decisions_reject_noise_and_reused_samples(self):
        with self.assertRaisesRegex(ValueError, "重复"):
            bridge.compare([(self.root, self.folder)] * 2)
        other = self.root.parent / "second"
        meta = read_case(self.folder / "plan.json")
        other.mkdir()
        save(other / "plan.json", dict(meta, seeds=[3, 4]))
        save(other / "checks.json", read_case(self.folder / "checks.json"))
        second = copy.deepcopy(self.summary)
        second["pairs_sha256"] = "b" * 64
        def judge():
            with patch.object(bridge, "experiment", side_effect=[self.summary, second]):
                return [d["decision"] for d in bridge.compare(
                    [(self.root, self.folder), (self.root, other)])["directions"]]
        self.assertEqual(set(judge()), {"DIRECT", "GM"})
        second["results"][0]["direct_us"] *= 2
        self.assertEqual(judge()[0], "REMEASURE")
        second["drift"]["status"] = "DRIFT"
        self.assertEqual(judge(), ["REMEASURE", "REMEASURE"])

    def test_reject_edited_inputs_outputs_or_timing(self):
        for file, keys, value in (
            ("plan.json", ("seeds", 0), 951),
            ("v1.py", (), b"raise AssertionError('never run')"),
            ("lowered-v2.txt", (), PRE.encode()),
            ("final.json", (1, "final", "output"), "0" * 64),
            ("pairs.plan.json", ("frozen",), "0" * 64),
            ("pairs.json", ("rows", 0, 1), 12.75),
            ("result.json", ("results", 1, "extra_logical_bytes"), 0),
        ):
            with (self.subTest(file=file), changed(self.folder / file, *keys, value=value),
                  self.assertRaises(ValueError)):
                bridge.experiment(self.root, self.folder, offline=True)
        for i in (1, 2):
            keys = (i, "checked", 1, "scratch")
            with (self.subTest(variant=i), changed(self.folder / "checks.json", *keys, value="0" * 64),
                  changed(self.folder / "final.json", *keys, value="0" * 64),
                  self.assertRaisesRegex(ValueError, "中间量摘要")):
                bridge.experiment(self.root, self.folder, offline=True)
