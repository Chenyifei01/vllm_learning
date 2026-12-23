"""Compile generated headers against the synchronous Ascend C host doubles."""

import copy
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from ascend950_agent.offline.emit import emit
from ascend950_agent.offline.graph import analyze


HERE = Path(__file__).resolve().parent
COMPILER = shutil.which("g++")
SPEC = dict(shape=[13, 64], dtype="fp32")
PARAMS = dict(tile=256, buffers=2, elements=13 * 64)


def fused():
    return analyze("""def golden(x, y, z, w):
    a = x + y
    b = a * z
    return b.square() + w * a
""", dict.fromkeys("xyzw", SPEC))


class EmitTests(unittest.TestCase):
    def test_shape_and_budget_contract(self):
        src = emit(fused(), **PARAMS)
        self.assertIn("generated_op(GM_ADDR x0, GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR y)", src)
        self.assertIn("10240 bytes", src)
        self.assertEqual(src.count("LoadAlign("), 4)
        self.assertEqual(src.count("StoreAlign("), 1)
        self.assertEqual(src.count("Mul("), 3)
        self.assertEqual(src.count("Add("), 2)
        for bad in (dict(tile=0), dict(tile=65), dict(tile=65536), dict(tile=64.0),
                    dict(elements=64), dict(elements=831), dict(elements=2**30),
                    dict(buffers=True), dict(buffers=0), dict(buffers=3)):
            with self.subTest(params=bad), self.assertRaises(ValueError):
                emit(fused(), **{**PARAMS, **bad})

    def test_reject_unsafe_graphs(self):
        for source, inputs in (
            ("x + 1", {"x": SPEC}),
            ("x + y", {"x": SPEC, "y": dict(shape=[64], dtype="fp32")}),
            ("x.sum(1)", {"x": SPEC}),
            ("x.float()", {"x": {**SPEC, "dtype": "fp16"}}),
            ("x / x", {"x": SPEC}),
            ("x + x, x*x", {"x": SPEC}),
            ("x*x", {"x": {**SPEC, "dtype": "bf16"}}),
            ("x + x + x + x + x + x + x + x + x + x", {"x": SPEC}),
            ("x + y + z + w + u", dict.fromkeys("xyzwu", SPEC)),
        ):
            graph = analyze(f"def golden({', '.join(inputs)}): return {source}", inputs)
            with self.subTest(source=source), self.assertRaises(ValueError):
                emit(graph, **PARAMS)
        for field, value in (("id", "n0"), ("args", ["n0", "bad"]), ("shape", [832]),
                             ("attrs", {"alpha": 2}), ("contiguous", False), ("layout", "NZ")):
            graph = fused()
            graph["nodes"][-1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                emit(graph, **PARAMS)

    def test_ir_labels_never_interpolated(self):
        original = fused()
        graph = copy.deepcopy(original)
        ident = "x);\n#error injected"
        graph["tensors"][0]["name"] = graph["nodes"][0]["attrs"]["name"] = ident
        graph["outputs"][0] = graph["nodes"][-1]["id"] = ident
        self.assertEqual(emit(original, **PARAMS), emit(graph, **PARAMS))

    @unittest.skipUnless(COMPILER, "g++ is required to execute generated C++")
    def test_native(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            folder = Path(tmp)
            env = dict(os.environ, TEMP=".", TMP=".", TMPDIR=".")
            single = analyze("def golden(x): return x ** 2", {"x": SPEC})
            (folder / "single.h").write_text(emit(single, tile=1024, buffers=1, elements=832))
            (folder / "generated.h").write_text(emit(fused(), **PARAMS))
            (folder / "main.cpp").write_text(HARNESS)
            program = folder / ("main.exe" if os.name == "nt" else "main")
            subprocess.run([COMPILER, "-save-temps=obj", "-std=c++17", "-O1", "-fno-fast-math", "-Wall", "-Wextra",
                            "-I", "../native", "main.cpp", "-o", program.name], cwd=folder,
                           env=env, timeout=90, check=True)
            subprocess.run([program], cwd=folder, env=env, timeout=30, check=True)


HARNESS = r"""
#include "kernel_operator.h"
#include <limits>
namespace single {
#include "single.h"
}
#include "generated.h"

int main() {
    constexpr unsigned groups = 13, n = groups * 64;
    AscendC::unwritten = std::numeric_limits<float>::infinity();
    std::vector<float> x(n), y(n), z(n), w(n), out(n + 2);
    for (unsigned i = 0; i < n; ++i) {
        x[i] = static_cast<int>(i % 13) - 6;
        y[i] = i % 5;
        z[i] = i % 7;
        w[i] = i % 11;
    }
    for (unsigned blocks : {1, 2, 3, 4, 7, 13, 56}) {
        AscendC::blocks = blocks;
        for (bool fused : {false, true}) {
            std::fill(out.begin(), out.end(), AscendC::unwritten);
            const unsigned tile = fused ? 256 : 1024;
            const unsigned inputs = fused ? 4 : 1;
            const unsigned buffers = fused ? 2 : 1;
            for (unsigned b = 0; b < blocks; ++b) {
                AscendC::block = b;
                AscendC::stats = {};
                auto dst = reinterpret_cast<GM_ADDR>(out.data() + 1);
                if (fused) generated_op((GM_ADDR)x.data(), (GM_ADDR)y.data(), (GM_ADDR)z.data(),
                                        (GM_ADDR)w.data(), dst);
                else single::generated_op((GM_ADDR)x.data(), dst);
                unsigned elems = (groups / blocks + (b < groups % blocks)) * 64;
                unsigned tiles = (elems + tile - 1) / tile;
                auto stats = AscendC::stats;
                assert(stats.elementsRead == elems * inputs);
                assert(stats.reads == tiles * inputs && stats.writes == tiles);
                assert(stats.bufferBytes == (elems ? tile * 4 * (inputs + 1) * buffers : 0));
            }
            assert(out.front() == AscendC::unwritten && out.back() == AscendC::unwritten);
            for (unsigned i = 0; i < n; ++i) {
                float a = x[i] + y[i], b = a * z[i];
                assert(out[i + 1] == (fused ? b * b + w[i] * a : x[i] * x[i]));
            }
        }
    }
}
"""
