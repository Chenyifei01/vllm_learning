"""Compile only freshly generated headers against synchronous CPU test doubles."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from ..evaluator import require


def check(graph, layout, headers):
    """NumPy interprets the DAG. No user Python, previously saved headers or binaries run."""
    import numpy as np

    compiler = shutil.which("g++")
    require(compiler and headers, "主机验证需要 g++ 和可生成的逐元素候选")
    n = layout["domain"]["valid_elements"]
    require(n <= 2**24, "主机快速验证最多覆盖 2^24 个元素，请选择较小的验证场景")
    inputs = [node for node in graph["nodes"] if node["op"] == "input"]
    blocks = layout["partition"]["blocks"]
    native = Path(__file__).resolve().parents[1] / "tests" / "native"
    results = []
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        folder = Path(tmp).resolve()
        # MinGW may garble absolute paths containing non-ASCII characters.
        # Keep all compiler paths relative to this isolated working directory.
        env = dict(os.environ, TMP=".", TEMP=".", TMPDIR=".")
        shutil.copyfile(native / "kernel_operator.h", folder / "kernel_operator.h")
        harness = _program(n, len(inputs), blocks)
        (folder / "test.cpp").write_text(harness, encoding="ascii")
        for name, content in headers.items():
            (folder / "candidate.h").write_text(content, encoding="ascii")
            program = folder / ("test.exe" if os.name == "nt" else "test")
            subprocess.run([compiler, "-save-temps=obj", "-std=c++17", "-O1", "-ffp-contract=off", "-fno-fast-math",
                            "-I", ".", "test.cpp", "-o", program.name], cwd=folder, env=env,
                           check=True, timeout=90)
            subprocess.run([program], cwd=folder, env=env, check=True, timeout=60)
            actual = np.fromfile(folder / "result.bin", np.float32)
            require(actual.size == n, "主机返回的元素数与 Golden 不符")
            for start in range(0, n, 65536):
                end = min(n, start + 65536)
                index = np.arange(start, end, dtype=np.int64)
                values = {node["id"]: (((index * (j + 3) + j * 13) % 127 - 63) / 64).astype(np.float32)
                          for j, node in enumerate(inputs)}
                for node in graph["nodes"]:
                    if node["op"] != "input":
                        op = {"add": np.add, "mul": np.multiply, "square": np.square}[node["op"]]
                        values[node["id"]] = op(*(values[k] for k in node["args"]))
                target = values[graph["outputs"][0]]
                require(np.isfinite(target).all() and np.array_equal(actual[start:end], target),
                        f"{name} 主机逐元素比对失败，区间 [{start}, {end})")
            results.append(dict(file=name, checked=n, blocks=blocks, mismatches=0, guards_intact=True))
    return dict(origin="host", reference="numpy_dag", results=results, device_verified=False)


def _program(n, count, blocks):
    args = ", ".join(f"(GM_ADDR)x[{j}].data()" for j in range(count))
    return f"""
#include "candidate.h"
#include <limits>
#include <fstream>

int main() {{
    constexpr unsigned n = {n};
    AscendC::unwritten = std::numeric_limits<float>::infinity();
    std::vector<float> x[{count}];
    for (unsigned j = 0; j < {count}; ++j) {{
        x[j].resize(n);
        for (unsigned i = 0; i < n; ++i)
            x[j][i] = (int((i * (j + 3) + j * 13) % 127) - 63) / 64.0f;
    }}
    std::vector<float> out(n + 2, AscendC::unwritten);
    AscendC::blocks = {blocks};
    for (uint32_t i = 0; i < AscendC::blocks; ++i) {{
        AscendC::block = i;
        AscendC::stats = {{}};
        generated_op({args}, (GM_ADDR)(out.data() + 1));
    }}
    if (out.front() != AscendC::unwritten || out.back() != AscendC::unwritten) return 1;
    std::ofstream f("result.bin", std::ios::binary);
    f.write((const char*)(out.data() + 1), n * sizeof(float));
    f.close();
    return f ? 0 : 2;
}}
"""
