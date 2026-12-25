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
from . import feedback
from .debug import diagnose
from .mix_profile import observe_mix
from .plan import MIXED, expand, load, save, signature, write

METRICS = "PipeUtilization,Memory,L2Cache"
MIX_PROFILE_ATTEMPTS = 4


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


def _diagnostic(design, folder, i):
    v = design["variants"][i]
    if design["kind"] in MIXED:
        schedule = design.get("query_schedule")
        tiles = schedule["tiles"] if schedule and v["blocks"] == schedule["blocks"] else None
        profile = observe_mix(folder, v["blocks"], v["gm_to_l1_bytes"], attention=design["kind"] == "attention",
                              query_tiles=tiles)
        if design["kind"] == "attention" and profile["experiment"]:
            hint = profile["experiment"]
            if hint["basis"].startswith("aiv_vec_") or hint["direction"] == "algorithm":
                hint.update(direction="algorithm", change="分开验证融合指数差与预计算分母倒数。",
                            expected="AIV 向量或标量耗时下降，在线归一化的输出仍满足容差。")
            elif hint["direction"] == "tiling":
                hint.update(change="保持查询分块和流水级数，改变 KV 块宽。",
                            expected="核对两次矩阵乘和在线归一化的负载变化，最慢工作块耗时下降。")
        basic = profile["basic"]
        require(basic.get("op_name") == v["symbol"] + "_kernel" and basic.get("op_type", "").lower() == "mix"
                and basic.get("block_dim") == str(v["blocks"])
                and basic.get("mix_block_dim") == str(2 * v["blocks"]), "MIX 采集与内核或分块不符")
        return dict(profile, csv={p.name: sha(p.read_bytes()) for p in folder.glob("*.csv")})
    profile = observe(folder)
    basic = profile["basic"]
    require(basic["op_name"] == v["symbol"] + "_kernel" and int(basic["block_dim"]) == v["blocks"],
            "采集与候选或工作块不符")
    planned = sum(design["inputs"])
    if design["kind"] == "rmsnorm":
        planned += (v["blocks"] - 1) * design["cols"]
    metrics = profile["metrics"]
    kb = metrics.get("gm_to_ub_kb")
    issue = transfer_warning(kb, planned * 4)
    if not issue and design["kind"] == "softmax" and design["cols"] >= 128:
        # These kernels read each row once. Allow ample room for cache-line
        # rounding, but reject contradictory or grossly inflated counters.
        if kb * 1024 > 2 * planned * 4 or any(
                metrics.get(k, 0) <= 0 for k in ("aiv_vec_mean_us", "aiv_mte2_mean_us")):
            issue = "单次读取的 Softmax 搬运量或向量、读入流水计数异常，暂停据此推断瓶颈。"
    if issue:
        profile["warnings"].append(issue)
        profile["experiment"] = None
    return dict(profile, issue=issue, csv={p.name: sha(p.read_bytes()) for p in folder.glob("*.csv")})


def _archives(design, root, i):
    """Ordered destinations for rejected captures. The latest always stays at profile-vN."""
    if design["kind"] not in feedback.KINDS:
        return []
    limit = MIX_PROFILE_ATTEMPTS if design["kind"] in MIXED else 2
    return [root / f"profile-v{i}-first"] + [root / f"profile-v{i}-attempt-{n}" for n in range(2, limit)]


def diagnostic(design, root, i):
    """Rebuild every retry from its own tables. Only adjacent clean residuals can match."""
    label = f"profile-v{i}"

    def memory_digest(data):
        return next(h for name, h in data["csv"].items() if name.startswith("Memory"))

    archived = set(root.glob(label + "-*"))
    ordered = _archives(design, root, i)[:len(archived)]
    require(archived == set(ordered), "补采记录不连续或超过次数上限")
    previous, history = None, []
    for folder in [*ordered, root / label]:
        data = _diagnostic(design, folder, i)
        residual = data["metrics"].get("residual_blocks")
        size = data["metrics"].get("residual_bytes_per_block", 128)
        residual_issue = f"AIC 出现额外读写，需独立补采确认同一组分块的 {size} B 配对读写。"
        repeat = None
        if residual and previous and previous["issue"] == residual_issue:
            repeat = previous["metrics"]["residual_blocks"]
            require(memory_digest(previous) != memory_digest(data), "相邻补采的 Memory 表完全相同，无法独立确认")
        if residual and not data["issue"] and residual != repeat:
            data["issue"] = residual_issue
            data["experiment"] = None
        if history:
            data["first_attempt"] = history[0]["diagnosis"]
        if len(history) > 1:
            data["prior_attempts"] = history.copy()
        if folder not in archived:
            return data
        digest = signature(data)
        launch_id = signature(read_case(folder / "launch.json"))
        require(data["issue"] and signature(read_case(folder / "diagnosis.json")) == digest
                and launch_id == signature(read_case(root / f"launch-v{i}.json")),
                f"{folder.name} 补采前的异常、启动构建或精度记录不一致")
        # Legacy two-capture runs only bound the first diagnosis. Longer
        # chains additionally bind the retained launch logs at every step.
        logs = {}
        if len(ordered) > 1:
            logs = {p.name: sha(p.read_bytes()) for p in folder.glob("*.log")}
            require("profile.log" in logs, f"{folder.name} 缺少采集日志")
        history.append(dict(diagnosis=digest, launch=launch_id, logs=logs))
        previous = data


def _collect_once(root, design, i):
    label = f"profile-v{i}"
    config = "config.json"
    if i:
        config = "settings.json" if (root / "settings.json").exists() else feedback.EXPLORATION
    with tempfile.TemporaryDirectory() as temp:
        name = design["variants"][i]["symbol"] + "_kernel"
        # Warm the profiler's own replays separately from the graph holdout.
        warmup = ["--warm-up=10"] if design.get("query_schedule") else []
        launch(root, label, ["msopprof", "--aic-metrics", METRICS, *warmup, "--launch-count", "1",
                             "--kernel-name", name, "--output", temp, sys.executable, "-B", "-m",
                             "ascend950_agent.tl.runtime", str(root), config, str(i)])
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


def failed_captures(root, design, i):
    """Read only the expected capture paths, never paths from a failure manifest."""
    folders = [*_archives(design, root, i), root / f"profile-v{i}"]
    return {(folder / "diagnosis.json").relative_to(root).as_posix(): read_case(folder / "diagnosis.json")
            for folder in folders}


def collect_profile(root, design, i):
    label = f"profile-v{i}"
    archives = _archives(design, root, i)
    report = _collect_once(root, design, i)
    for attempt, folder in enumerate(archives, 2):
        if not report["issue"]:
            break
        # Retain the complete suspect launch. Never retry any graph timing here.
        (root / label).rename(folder)
        (root / (label + ".log")).rename(folder / "profile.log")
        for log in root.glob(label + ".init-*.log"):
            log.rename(folder / log.name)
        (root / f"launch-v{i}.json").rename(folder / "launch.json")
        print(f"v{i} 计数异常，保留现场并进行第 {attempt}/{len(archives) + 1} 次采集", flush=True)
        report = _collect_once(root, design, i)
    if design["kind"] in MIXED and report["issue"]:
        message = f"MIX 采集 {MIX_PROFILE_ATTEMPTS} 次仍有异常，请检查 {label}/diagnosis.json"
        attempts = [dict(record=path, digest=signature(data))
                    for path, data in failed_captures(root, design, i).items()]
        save(root / "failure.json", dict(diagnose(label, message), stage=label, attempts=attempts))
        raise ValueError(message)
    return report


def extend(root, design, profile, winner=None):
    design, evidence = expand(design, profile, winner)
    save(root / ("refinement.json" if winner is None else "feedback.json"), evidence)
    for v in evidence["added"]:
        with (root / f"v{v['id']}.py").open("xb") as f:
            f.write(design["variants"][v["id"]]["source"].encode())
    print(f"msOpProf v{winner or 0} {evidence['basis']} → 追加 {len(evidence['added'])} 个候选", flush=True)
    return design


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
    adaptive = design["kind"] in feedback.KINDS
    if design["kind"] in MIXED:
        require(os.environ["TILELANG_DEFAULT_TARGET"] == "pto", "MIX 直通验证需要 PTO 生成代码")
    config = dict(protocol=feedback.PROTOCOL if adaptive else "tl950-v1",
                  seed=args.seed, batches=args.batches, rounds=args.rounds, plan=signature(design),
                  device=args.device, frequency=args.frequency, arch=3510, chip=chip,
                  backend=os.environ["TILELANG_DEFAULT_TARGET"])
    if getattr(args, "fine", False):
        config["min_gain"] = 0.005
    save(root / "config.json", config)
    initial = collect_profile(root, design, 0)
    pilot = 0
    if adaptive:
        design = extend(root, design, initial)
        (root / "explore").mkdir()
        save(root / feedback.EXPLORATION, feedback.settings(config, design, initial))
        launch(root, "explore", [sys.executable, "-B", "-m", "ascend950_agent.tl.runtime",
                                 str(root), feedback.EXPLORATION])
        pilot, _ = feedback.verify_exploration(root, config, design, initial)
        sample = collect_profile(root, design, pilot) if pilot else initial
        design = extend(root, design, sample, pilot)
    save(root / "settings.json", feedback.settings(config, design, initial))
    launch(root, "tune", [sys.executable, "-B", "-m", "ascend950_agent.tl.runtime", str(root), "settings.json"])
    choice = read_case(root / "result.json")["version"]
    if choice and choice != pilot:
        collect_profile(root, design, choice)
    return choice
