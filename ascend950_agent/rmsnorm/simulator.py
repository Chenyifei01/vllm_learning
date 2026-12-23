"""Functional checks with a single simulated AIV, never sent to the board judge."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..calibrate import FLAGS
from ..evaluator import require
from .board import HERE, digest, parse, save
from .golden import compare, generate, golden
from .policy import VARIANTS, plan


def trace_stats(path):
    """Read 950 SIMD events by instruction type. Several pipes share PID 0."""
    data = json.loads(path.read_text(encoding="utf-8"))
    windows = {"vector": [], "read": [], "write": []}
    sizes = {"read": [], "write": []}
    for e in data["traceEvents"]:
        if e.get("ph") != "X" or e["dur"] <= 0:
            continue
        detail = e.get("args", {}).get("detail", {})
        if isinstance(detail, str):
            detail = json.loads(detail)
        kind = detail.get("instr_type", "")
        if kind in {"RVECEX", "RVECLD", "RVECST"}:
            pipe = "vector"
        elif e["pid"] in (60, 70) and detail.get("processed_bytes", 0) > 0:
            pipe = "read" if e["pid"] == 60 else "write"
            sizes[pipe].append(detail["processed_bytes"])
        else:
            continue
        windows[pipe].append((e["ts"], e["ts"] + e["dur"]))

    def busy(intervals):
        end = float("-inf")
        total = 0
        for a, b in sorted(intervals):
            total += max(0, b - max(end, a))
            end = max(end, b)
        return total

    require(all(windows.values()), "仿真 trace 缺少向量或搬运明细")
    dma = windows["read"] + windows["write"]
    overlap = busy(dma) + busy(windows["vector"]) - busy(dma + windows["vector"])
    return dict(gm_to_ub_bytes=sum(sizes["read"]), ub_to_gm_bytes=sum(sizes["write"]),
                read_transfers=len(sizes["read"]), write_transfers=len(sizes["write"]),
                dma_fraction_overlapped_by_vector=max(0, min(1, overlap / busy(dma))))


def inspect(root):
    """Cross-check simulated transfers with the contract, never infer board speed."""
    accuracy = json.loads((root / "accuracy.json").read_text(encoding="utf-8"))
    require(accuracy["origin"] == "simulator" and accuracy["blocks"] == 1 and accuracy["passed"] is True,
            "需要已通过精度验证的单核仿真记录")
    spec = plan(accuracy["rows"], 1)
    variants = list(map(int, accuracy["versions"]))
    result = {}
    for i, v in enumerate(variants):
        prefix = f"**/*/{i}" if len(variants) > 1 else "*"
        paths = list((root / "trace").glob(f"{prefix}/simulator/core0.veccore0/trace.json"))
        require(len(paths) == 1, f"找不到唯一的 v{v} 仿真 trace")
        stats = trace_stats(paths[0])
        stats["matches_plan"] = all(stats[k] == spec["candidates"][v][k]
                                    for k in ("gm_to_ub_bytes", "ub_to_gm_bytes"))
        result[v] = stats
    return dict(origin="simulator", transfers=result)


def simulate(out: Path, versions: list[int]):
    require(versions and len(set(versions)) == len(versions) and
            all(i in range(len(VARIANTS)) for i in versions), "仿真版本重复或越界")
    require(shutil.which("bisheng") and shutil.which("msopprof"), "需要加载仿真器和编译环境")
    out.mkdir(parents=True, exist_ok=False)
    rows = 3
    jobs = [(i, 0, 0) for i in versions]
    x, gamma = generate(rows, 950)
    x.tofile(out / "x.bin")
    gamma.tofile(out / "gamma.bin")
    (out / "jobs.txt").write_text(f"{rows} {len(jobs)}\n" + "".join(f"{i} 0 0\n" for i in versions),
                                  encoding="ascii")
    subprocess.run(["bisheng", str(HERE / "runner.asc"), *FLAGS, "-DRMS_SIM_ONE_BLOCK", "-g",
                    "-o", "rms_sim"], cwd=out, timeout=300, check=True)
    cmd = ["msopprof", "simulator", "--soc-version=Ascend950DT_9574", "--output=trace",
           "--timeout=120", f"--launch-count={len(jobs)}", "./rms_sim"]
    with (out / "sim.log").open("w", encoding="utf-8") as log:
        subprocess.run(cmd, cwd=out, timeout=7500, stdout=log, stderr=subprocess.STDOUT, check=True)
    log = (out / "sim.log").read_text(encoding="utf-8", errors="replace")
    parse(log, rows, jobs, 1)
    reference = golden(x, gamma)
    checks = {v: compare(np.fromfile(out / f"y{v}.bin", np.float32).reshape(x.shape), reference)
              for v in versions}
    report = dict(origin="simulator", rows=rows, blocks=1, binary=digest(out / "rms_sim"),
                  kernel=digest(HERE / "kernel.h"), versions=checks,
                  passed=all(check["passed"] for check in checks.values()))
    save(out / "accuracy.json", report)
    require(report["passed"], "仿真结果与 Golden 不一致")
    return report
