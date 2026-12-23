"""Explicit Ascend 950 adapter for generated FP32 pointwise kernels."""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import warnings
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..calibrate import FLAGS, read_device
from ..evaluator import ORDERED_PROTOCOL, context_id, require
from ..judge import human, read_case, run
from ..msopprof_reader import transfer_warning
from ..rmsnorm.board import METRICS, checked_command, digest, parse, save
from ..rmsnorm.policy import REPEATS, WARMUP, ordered_baselines, schedule, split
from .agent import artifacts, prepare, sha
from .profiling import observe


HERE = Path(__file__).resolve().parent
ATOL, RTOL = 2e-6, 1e-5


def bundle(plan):
    """Rebuild from the typed graph, never compile a submitted or previously saved header."""
    d = plan["design"]
    require(d["codegen_supported"], "该 Golden 尚不支持实板代码生成")
    count = len(plan["graph"]["tensors"]) - 1
    size = d["domain"]["valid_elements"]
    require(size <= 2**24, "快速验证入口最多覆盖 2^24 个元素")
    blocks = d["partition"]["blocks"]
    report, files = artifacts(plan)
    versions = report["generated"]
    require(1 <= len(versions) <= 2, "只支持单缓冲和可选的双缓冲版本")
    lines = ['#include "kernel_operator.h"', f"#define INPUT_COUNT {count}",
             f"#define ELEMENTS {size}", f"#define BLOCKS {blocks}", f"#define VARIANTS {len(versions)}"]
    for i, item in enumerate(versions):
        code = files[item["file"]]
        for symbol in ("generated_detail", "generated_op"):
            code = code.replace(symbol, f"{symbol}_v{i}")
        lines.append(code)
    return "\n".join(lines), size, blocks, list(range(len(versions)))


def oracle(graph, size, seed):
    """Use bounded independent FP32 inputs and interpret the graph with NumPy."""
    inputs, values = [], {}
    rng = np.random.default_rng(seed)
    for node in graph["nodes"]:
        if node["op"] == "input":
            x = rng.uniform(-0.75, 0.75, size).astype(np.float32)
            x[:4] = np.roll([0.0, -0.5, 0.5, 1e-7], len(inputs))
            inputs.append(x)
            value = x
        else:
            op = {"mul": np.multiply, "add": np.add, "square": np.square}[node["op"]]
            value = op(*(values[k] for k in node["args"]))
        values[node["id"]] = value
    expected = values[graph["outputs"][0]]
    require(np.isfinite(expected).all(), "当前输入导致参考值溢出，不能进行验收")
    return inputs, expected


def verify_output(file, expected):
    require(file.stat().st_size == expected.size * 4, "输出字节数与 Golden 不同")
    actual = np.fromfile(file, np.float32)
    require(actual.shape == expected.shape, "输出长度与 Golden 不同")
    error = np.abs(actual.astype(np.float64) - expected)
    bad = ~np.isfinite(actual) | (error > ATOL + RTOL * np.abs(expected.astype(np.float64)))
    return dict(checked=int(actual.size), mismatches=int(bad.sum()), passed=not bad.any(),
                max_abs=float(error.max()) if np.isfinite(error).all() else None, output=digest(file))


def freeze(plan, hardware, build, input_hash, seed, batches):
    ctx = dict(plan["query"], **hardware, golden=plan["source_sha256"], inputs=input_hash,
               scope="acl_event_batch", cache="warm", slots=1, repeats=REPEATS, warmup=WARMUP,
               blocks=plan["design"]["partition"]["blocks"], scenario_id=plan["scenario_id"],
               build=build + "/v0", baseline_protocol=ORDERED_PROTOCOL, seed=seed, batches=batches,
               atol=ATOL, rtol=RTOL, contiguous=True)
    return dict(id="pointwise-" + plan["scenario_id"][:16], origin="board", context=ctx,
                tensors=plan["graph"]["tensors"])


def groups_for(variants, batches, seed):
    require(20 <= batches <= 128 and 0 <= seed < 2**32, "批次需为 20 至 128，种子需为 uint32")
    return schedule(0, variants[1:], batches, seed, True) if len(variants) > 1 else [[0]] * batches


def decision(frozen, groups, samples):
    key = context_id(frozen)
    alone, pairs = split(0, groups, samples)
    trials = []
    if 1 in pairs:
        base = frozen["context"]["build"]
        trials.append(dict(direction="pipeline", base=base, build=base[:-1] + "1", pairs_us=pairs[1],
                           context_id=key, correct=True, record="holdout.log"))
    case = dict(frozen, verification=dict(context_id=key, passed=True, record="verification.json"),
                timing=dict(context_id=key, samples_us=alone, independent=True, holdout=True,
                            ordered_baselines_us=ordered_baselines(0, groups, samples), record="holdout.log"),
                search=dict(trials=trials, paired_holdout=True, pending=["改变分块粒度，验证非对齐场景"]))
    return case, run([case], [])


def _profile(root, dest, version, blocks, plan, build):
    tables = list(root.rglob("OpBasicInfo*.csv"))
    require(len(tables) == 1, "需要一个且仅一个被测 kernel")
    dest.mkdir()
    for name in ("OpBasicInfo", "Memory", "PipeUtilization", "L2Cache"):
        files = [p for p in tables[0].parent.glob(name + "*.csv") if p.stem.split("_")[0] == name]
        require(len(files) == 1, f"缺少唯一的 {name} 表")
        shutil.copyfile(files[0], dest / files[0].name)
    binding, report = _diagnose(dest, version, blocks, plan, build)
    save(dest / "binding.json", binding)
    save(dest / "diagnosis.json", report)


def _diagnose(dest, version, blocks, plan, build):
    report = observe(dest)
    op = report["basic"]["op_name"]
    require(op == f"generated_op_v{version}" and int(report["basic"]["block_dim"]) == blocks,
            "采集与候选或工作块不符")
    issue = transfer_warning(report["metrics"].get("gm_to_ub_kb"), plan["analysis"]["traffic"]["read"])
    if issue:
        warnings.warn(f"{op} {issue}", RuntimeWarning)
    return dict(scenario_id=plan["scenario_id"], build=f"{build}/v{version}", kernel=op, blocks=blocks,
                csv_sha256={p.name: digest(p) for p in dest.glob("*.csv")}), report


def collect(args):
    plan = prepare(args.source.read_text(encoding="utf-8-sig"), read_case(args.spec))
    code, size, blocks, variants = bundle(plan)
    groups = groups_for(variants, args.batches, args.seed)
    target, out = plan["spec"]["target"], args.out
    device = SimpleNamespace(device=args.device, frequency=args.frequency, soc=target["soc"])
    require(device.device.lower() not in {"demo", "simulator", "simulated"}, "需提供真实设备标识")
    compiler = shutil.which("bisheng")
    require(compiler and shutil.which("msopprof"), "请在已加载 CANN 的空闲 950 上运行 collect")
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        header = work / "candidates.h"
        header.write_bytes(code.encode("ascii"))
        runner = HERE / "pointwise.asc"
        checked_command(work, out, [compiler, str(runner), "-I", str(work), *FLAGS, "-o", "point"], "build")
        build = digest(work / "point")
        inputs, expected = oracle(plan["graph"], size, args.seed)
        files = [work / f"x{i}.bin" for i in range(len(inputs))]
        for data, path in zip(inputs, files):
            data.tofile(path)
        inputs_sha = digest(*files)
        hardware = None

        def execute(label, jobs, profile=False):
            nonlocal hardware
            command = ["./point"]
            if profile:
                command = ["msopprof", "--aic-metrics", METRICS, "--launch-count", "1",
                           "--output", label, *command]
            for v, repeats, _ in jobs:
                if not repeats:
                    (work / f"y{v}.bin").unlink(missing_ok=True)
            text = f"{len(jobs)}\n" + "".join(f"{v} {r} {w}\n" for v, r, w in jobs)
            (work / "jobs.txt").write_text(text, encoding="ascii")
            log = checked_command(work, out, command, label)
            actual = read_device(log, device)
            require(actual["aiv"] == target["aiv"] and (not hardware or actual == hardware),
                    "设备或可用 AIV 与规划不一致")
            hardware = actual
            return parse(log, size, jobs, blocks)

        execute("verify", [(v, 0, 0) for v in variants])
        frozen = freeze(plan, hardware, build, inputs_sha, args.seed, args.batches)
        key = context_id(frozen)
        save(out / "frozen.json", dict(case=frozen, context_id=key, groups=groups,
                                       generated=digest(header), runner=digest(runner, HERE.parent / "bench/acl_backend.h"),
                                       flags=FLAGS, numpy=np.__version__))
        checks = [verify_output(work / f"y{v}.bin", expected) for v in variants]
        save(out / "verification.json", dict(context_id=key, checks=checks))
        require(all(c["passed"] for c in checks), "有候选未通过全量精度验证")
        for v in variants:
            label = f"profile-v{v}"
            execute(label, [(v, 0, 0)], True)
            require(verify_output(work / f"y{v}.bin", expected) == checks[v], "采集期间输出发生变化")
            _profile(work / label, out / label, v, blocks, plan, build)
        samples = execute("holdout", [(v, REPEATS, WARMUP) for group in groups for v in group])
        case, report = decision(frozen, groups, samples)
        save(out / "case.json", case)
        save(out / "judge.json", report)
        return report


def _runner_hashes():
    # Each file may have been checked out with LF or CRLF on the capture host.
    choices = []
    for path in (HERE / "pointwise.asc", HERE.parent / "bench/acl_backend.h"):
        lf = path.read_bytes().replace(b"\r\n", b"\n")
        choices.append((lf, lf.replace(b"\n", b"\r\n")))
    return {sha(b"".join(parts)) for parts in product(*choices)}


def replay(source, spec, root):
    """Check capture consistency and recompute the decision, without running CANN."""
    plan = prepare(source.read_text(encoding="utf-8-sig"), read_case(spec))
    code, size, blocks, variants = bundle(plan)
    saved = read_case(root / "frozen.json")
    ctx = saved["case"]["context"]
    seed, batches = ctx["seed"], ctx["batches"]
    groups = groups_for(variants, batches, seed)
    require(saved["groups"] == groups and saved["generated"] == sha(code.encode("ascii"))
            and saved["runner"] in _runner_hashes() and saved["flags"] == FLAGS,
            "候选源码、运行器、编译选项或采样计划不一致")
    device = SimpleNamespace(device=ctx["device"], frequency=ctx["frequency"], soc=plan["spec"]["target"]["soc"])
    build = ctx["build"].removesuffix("/v0")
    require(re.fullmatch("[0-9a-f]{64}", build), "缺少有效构建摘要")
    log = (root / "verify.log").read_text(encoding="utf-8")
    hw = read_device(log, device)
    require(hw["aiv"] == plan["spec"]["target"]["aiv"], "设备与规划不一致")
    parse(log, size, [(v, 0, 0) for v in variants], blocks)
    inputs, expected = oracle(plan["graph"], size, seed)
    h = hashlib.sha256()
    for data in inputs:
        h.update(data)
    frozen = freeze(plan, hw, build, h.hexdigest(), seed, batches)
    key = context_id(frozen)
    checks = read_case(root / "verification.json")
    require(frozen == saved["case"] and key == saved["context_id"] == checks["context_id"]
            and len(checks["checks"]) == len(variants), "冻结场景或验收记录不一致")

    def samples(label, jobs):
        text = (root / f"{label}.log").read_text(encoding="utf-8")
        require(read_device(text, device) == hw, "采集期间设备改变")
        return parse(text, size, jobs, blocks)

    limit = ATOL + RTOL * float(np.max(np.abs(expected)))
    for v, check in zip(variants, checks["checks"]):
        error = check["max_abs"]
        require(check["passed"] is True and check["checked"] == size and check["mismatches"] == 0
                and math.isfinite(error) and 0 <= error <= limit
                and re.fullmatch("[0-9a-f]{64}", check["output"]), "精度验收记录异常")
        if error == 0:
            require(check["output"] == sha(expected), "零误差输出与 Golden 摘要不一致")
        label = f"profile-v{v}"
        samples(label, [(v, 0, 0)])
        folder = root / label
        binding, report = _diagnose(folder, v, blocks, plan, build)
        require(binding == read_case(folder / "binding.json") and report == read_case(folder / "diagnosis.json"),
                "采集文件与绑定或诊断记录不一致")
    jobs = [(v, REPEATS, WARMUP) for group in groups for v in group]
    case, report = decision(frozen, groups, samples("holdout", jobs))
    require(case == read_case(root / "case.json") and report == read_case(root / "judge.json"),
            "原始计时与保存的评估结果不一致")
    return report


def main():
    p = argparse.ArgumentParser(description="生成、编译并独立测量逐元素候选，使用可见设备 0")
    p.add_argument("source", type=Path)
    p.add_argument("--spec", required=True, type=Path)
    p.add_argument("--device")
    p.add_argument("--frequency")
    p.add_argument("--seed", type=int)
    p.add_argument("--batches", type=int)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    try:
        if args.replay:
            if any(x is not None for x in (args.device, args.frequency, args.seed, args.batches)):
                p.error("回放只使用冻结参数")
            report = replay(args.source, args.spec, args.replay)
        else:
            if not args.device or not args.frequency:
                p.error("采集需要 --device 和 --frequency")
            args.seed = 950 if args.seed is None else args.seed
            args.batches = 64 if args.batches is None else args.batches
            report = collect(args)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
        else:
            human(report)
    except (ValueError, TypeError, OSError, KeyError, subprocess.SubprocessError) as exc:
        p.error(f"逐元素测量未完成。{exc}")


if __name__ == "__main__":
    main()
