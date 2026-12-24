"""Isolate profiling processes from independent graph timing and offline replay."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ..evaluator import require, valid_text
from ..judge import read_case
from ..msopprof_reader import transfer_warning
from ..offline.agent import sha
from ..offline.profiling import observe
from .debug import diagnose
from .plan import load, save, signature, write
from .policy import queue

METRICS = "PipeUtilization,Memory,L2Cache"


def probe():
    require(os.environ.get("TILELANG_DEFAULT_TARGET") in {"pto", "ascend"},
            "请在运行环境设置 TILELANG_DEFAULT_TARGET 为 pto 或 ascend")
    for name in ("asys", "msopprof", "bisheng"):
        require(shutil.which(name), f"未找到 {name}，请加载 CANN 环境")
    if os.environ["TILELANG_DEFAULT_TARGET"] == "pto":
        require(shutil.which("ptoas"), "未找到 ptoas")
    def info(kind):
        return subprocess.run(["asys", "info", "-r", kind], capture_output=True, text=True,
                              check=True, timeout=30).stdout
    hw, status = info("hardware"), info("status")
    require(re.findall(r"Arch Info\s*\|\s*(\d+)", hw) == ["3510"], "架构不符或不止一张卡")
    chips = re.findall(r"Chip Info\s*\|\s*Ascend\s*(950(?:DT|PR)_\w+)", hw)
    require(len(chips) == 1, "无法核实 950 完整型号")
    require(re.search(r"health\s*\|\s*Healthy\b", status, re.I) and
            re.search(r"AI Core Usage.*?\|\s*0\s*\|", status), "设备不健康或有其他作业运行")
    return "Ascend" + chips[0]


def launch(root, label, args):
    print(label, flush=True)
    log = root / (label + ".log")
    for attempt in range(3):
        with log.open("xb") as output:
            result = subprocess.run(args, stdout=output, stderr=subprocess.STDOUT, timeout=1200)
        trace = log.read_text(encoding="utf-8", errors="replace")
        # Some profiler versions return 0 even when the isolated worker failed.
        child_failed = "Child process exited with return value 1" in trace or "Get profiling data failed" in trace
        if not result.returncode and not child_failed:
            return
        if (attempt < 2 and label != "smoke" and "error code is 507033" in trace
                and "SetDevice" in trace and not re.search(r"compile v\d|Start profiling on device|verify v\d", trace)):
            log.rename(root / f"{label}.init-{attempt + 1}.log")
            time.sleep(4 * (attempt + 1))
            continue
        info = diagnose(label, trace)
        save(root / "failure.json", dict(info, stage=label))
        raise ValueError(f"{label} 失败，详见 {log.name} 和 failure.json")


def diagnostic(design, root, i):
    folder = root / f"profile-v{i}"
    profile = observe(folder)
    v = design["variants"][i]
    basic = profile["basic"]
    require(basic["op_name"] == v["symbol"] + "_kernel" and int(basic["block_dim"]) == v["blocks"],
            "采集与候选或工作块不符")
    planned = sum(design["inputs"])
    if design["kind"] == "rmsnorm":
        planned += (v["blocks"] - 1) * design["cols"]
    issue = transfer_warning(profile["metrics"].get("gm_to_ub_kb"), planned * 4)
    if issue:
        profile["warnings"].append(issue)
        profile["experiment"] = None
    return dict(profile, issue=issue, csv={p.name: sha(p.read_bytes()) for p in folder.glob("*.csv")})


def collect_profile(root, design, i):
    label = f"profile-v{i}"
    with tempfile.TemporaryDirectory() as temp:
        name = design["variants"][i]["symbol"] + "_kernel"
        launch(root, label, ["msopprof", "--aic-metrics", METRICS, "--launch-count", "1",
                             "--kernel-name", name, "--output", temp, sys.executable, "-B", "-m",
                             "ascend950_agent.tl.runtime", str(root), "config.json", str(i)])
        tables = list(Path(temp).rglob("OpBasicInfo*.csv"))
        require(len(tables) == 1, "缺少唯一 OpBasicInfo，无法归属采集")
        dest = root / label
        dest.mkdir()
        for kind in ("OpBasicInfo", "Memory", "PipeUtilization", "L2Cache"):
            files = [p for p in tables[0].parent.glob(kind + "*.csv") if p.stem.split("_")[0] == kind]
            require(len(files) == 1, f"缺少唯一 {kind} 表")
            shutil.copyfile(files[0], dest / files[0].name)
    report = diagnostic(design, root, i)
    save(dest / "diagnosis.json", report)
    return report


def run(args):
    design = load(args.source, args.spec)
    require(0 <= args.seed < 2**32 and 20 <= args.batches <= 128 and 1 <= args.rounds <= 3,
            "种子须为 uint32，批次数 20 到 128，确认轮数 1 到 3")
    require(valid_text(args.device) and args.device.lower() not in {"demo", "simulated", "simulator"}
            and valid_text(args.frequency), "需提供设备标签和频率策略")
    root = args.out.resolve()
    write(root, design)
    (root / "golden.txt").write_bytes(args.source.read_text(encoding="utf-8-sig").encode())
    save(root / "spec.json", read_case(args.spec))
    chip = probe()
    require(chip.split("_")[0] == design["target"]["soc"], "目标机型与规格不符")
    config = dict(protocol="tl950-v1", seed=args.seed, batches=args.batches, rounds=args.rounds, plan=signature(design),
                  device=args.device, frequency=args.frequency, arch=3510, chip=chip,
                  backend=os.environ["TILELANG_DEFAULT_TARGET"])
    save(root / "config.json", config)
    initial = collect_profile(root, design, 0)
    settings = dict(config, order=queue(design["variants"], initial))
    save(root / "settings.json", settings)
    launch(root, "tune", [sys.executable, "-B", "-m", "ascend950_agent.tl.runtime", str(root), "settings.json"])
    choice = read_case(root / "result.json")["version"]
    if choice:
        collect_profile(root, design, choice)
    return choice
