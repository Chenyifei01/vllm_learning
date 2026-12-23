"""Run with python -m ascend950_agent.calibrate from the repository root."""

import argparse
import hashlib
import json
import re
import select
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, astuple
from datetime import datetime, timezone
from pathlib import Path

from .calibration import SCHEMA, check_device, compare, plan, summarize
from .evaluator import require
from .judge import read_case

BENCH = Path(__file__).resolve().parent / "bench"
FLAGS = ["--npu-arch=dav-3510", "-std=c++17", "-O2", "-DASCENDC_DUMP=0"]


def encode(jobs, protocol):
    header = [len(jobs), protocol["batches"], protocol["repeats"], protocol["warmup"]]
    return "".join(" ".join(map(str, row)) + "\n" for row in [header, *map(astuple, jobs)])


def read_device(text, args):
    lines = [line for line in text.splitlines() if line.startswith("DEVICE ")]
    require(len(lines) == 1, "缺少唯一的设备信息")
    _, arch, aiv, name = lines[0].split(maxsplit=3)
    meta = dict(device=args.device, frequency=args.frequency, soc=args.soc, runtime_soc=name,
                arch=int(arch), aiv=int(aiv))
    check_device(meta)
    return meta


def decode(text, jobs, protocol):
    lines = [line.split() for line in text.splitlines() if line.startswith("VERIFIED ")]
    require(len(lines) == len(jobs), "探针结果不完整")
    points = []
    for job, line in zip(jobs, lines):
        require(tuple(map(int, line[1:7])) == astuple(job), "探针顺序或配置与计划不一致")
        require(len(line[7:]) == protocol["batches"], "采样批数与计划不同")
        points.append(dict(job=asdict(job), verified=True, batch_ms=list(map(float, line[7:]))))
    return points


def schedule(args, cores):
    protocol = dict(scope="acl_event_batch", repeats=args.repeats, batches=args.batches, warmup=args.warmup)
    jobs = plan(cores, protocol, args.sizes, args.slots, args.blocks)
    return jobs, protocol


def check_loops(assembly):
    """Recognize the two unspilled 950 VF loops, without relying on symbol addresses."""
    counts = []
    lines = assembly.splitlines()
    for i, line in enumerate(lines):
        match = re.search(r"VLOOP\w*\s+\w+,\s*#(1|8),\s*#1,\s*#1\s*$", line)
        if not match:
            continue
        length = int(match[1])
        body = lines[i + 1:i + 1 + length]
        adds = [re.search(r"VADD\.f32\s+(V\d+),\s*\1,\s*(V\d+),", op) for op in body]
        if len(adds) == length and all(adds):
            dst = {m[1] for m in adds}
            src = {m[2] for m in adds}
            if len(dst) == length and len(src) == 1 and not dst & src:
                counts.append(length)
    return sorted(counts)


def inspect_binary(binary):
    section = binary.with_suffix(".device")
    try:
        subprocess.run(["objcopy", "--dump-section", f".aicore_binary={section}",
                        str(binary), str(binary.with_suffix(".copy"))], check=True, timeout=60)
        assembly = subprocess.check_output(["llvm-objdump", "-d", str(section)], text=True, timeout=60)
        return check_loops(assembly)
    except (OSError, subprocess.SubprocessError):
        return []


def sample(binary, args):
    # Keep one ACL context between capability discovery and the sweep.
    with subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, bufsize=1) as process:
        try:
            require(select.select([process.stdout], [], [], 90)[0], "等待设备信息超时")
            meta = read_device(process.stdout.readline(), args)
            jobs, protocol = schedule(args, meta["aiv"])
            print(f"{meta['runtime_soc']} / {meta['aiv']} AIV / {len(jobs)} points", file=sys.stderr)
            stdout, _ = process.communicate(encode(jobs, protocol), timeout=1800)
            require(process.returncode == 0, f"设备探针退出码 {process.returncode}")
            return meta, protocol, decode(stdout, jobs, protocol)
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise


def collect(args):
    compiler = shutil.which("bisheng")
    require(compiler, "未找到 bisheng，请在已经加载 CANN 环境的 Ascend 950 主机上运行 collect")
    require(not args.out.exists(), f"已存在 {args.out}，请使用新的采集文件名")
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp) / "bench950"
        sources = hashlib.sha256()
        for name in ("probe.asc", "acl_backend.h", "driver.h", "traffic_probe.h", "vf_probe.h"):
            sources.update((BENCH / name).read_bytes())
        subprocess.run([compiler, str(BENCH / "probe.asc"), *FLAGS, "-o", str(binary)],
                       stdout=sys.stderr, check=True, timeout=300)
        loops = inspect_binary(binary)
        meta, protocol, points = sample(binary, args)
        return dict(schema=SCHEMA, origin="board", hardware=meta, protocol=protocol,
                    collected_utc=datetime.now(timezone.utc).isoformat(), compiler_flags=FLAGS,
                    source_sha256=sources.hexdigest(), binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                    vf_loop_add_counts=loops, points=points)


def demo():
    # Explicitly artificial curves for exercising the offline path, never board evidence.
    protocol = dict(scope="acl_event_batch", repeats=32, batches=20, warmup=4)
    hardware = dict(device="simulated", soc="Ascend950DT", runtime_soc="Ascend950DT",
                    arch=3510, aiv=56, frequency="simulated-fixed")
    jobs = plan(56, protocol, [65536, 4194304], [1, 2], [56])
    points = []
    for job in jobs:
        if job.pattern == 4:
            us = 3 + job.rounds * (0.004 if job.chains == 1 else 0.008)
        else:
            us = 3 + job.bytes_per_launch / (1_200_000 if job.slots == 1 else 900_000)
        samples = [us * (1 + (i % 5 - 2) * 0.002) * 32 / 1000 for i in range(20)]
        points.append(dict(job=asdict(job), verified=True, batch_ms=samples))
    return dict(schema=SCHEMA, origin="demo", hardware=hardware, protocol=protocol, points=points)


def show(report):
    if "runs" in report:
        print(f"{report['runs']} 轮实板采集，{report['usable']}/{len(report['points'])} 个读写点可作经验参照")
        print("Probe                       n   轮内最宽    跨轮差异   状态")
        for r in report["points"]:
            print(f"{r['name']:<27} {len(r['run_medians_us']):2}   {r['max_width']:8.2%}   "
                  f"{r['spread']:8.2%}   {r['status']}")
        return
    meta = report["hardware"]
    print("模拟数据，仅演示计算" if report["origin"] == "demo" else "实板记录，作为同条件经验参照")
    print(f"{meta['soc']} / {meta['aiv']} AIV / {meta['device']} / {meta['frequency']}")
    print("读写格式为 模式/元素数/块数/地址组数，VF 格式为 链数x轮数")
    print("Probe                       median μs       interval μs     logical GB/s")
    for row in report["points"]:
        stats = row["us"]
        low, high = stats["interval"]
        bw = f"{row['logical_gb_s']:10.2f}" if "logical_gb_s" in row else "         —"
        print(f"{row['name']:<28}{stats['median']:9.3f}  [{low:8.3f},{high:8.3f}]  {bw}")
    for fit in report["vf"]:
        info = f"VF {fit['chains']} 链  {fit['status']}"
        if fit["status"] == "ESTIMATE":
            info += f"  {fit['ns_per_round']:.3f} ns/轮，{fit['elements_per_us']:.2f} 元素/μs"
        print(info)
    print("add 含计算，copy/64/1/1 含最小搬运，轮换地址不保证冷缓存。")


def main():
    parser = argparse.ArgumentParser(description="Ascend 950 FP32 硬件微基准")
    subs = parser.add_subparsers(dest="action", required=True)
    preview = subs.add_parser("plan", help="按假设的可用核数预览任务，不启动设备")
    preview.add_argument("--aiv", type=int, required=True)
    board = subs.add_parser("collect", help="用 BiSheng 编译并在可见设备 0 上采集")
    board.add_argument("--soc", choices=("Ascend950PR", "Ascend950DT"), required=True)
    board.add_argument("--device", required=True, help="目标物理设备的本地标识")
    board.add_argument("--frequency", required=True, help="实际采用的频率策略标识")
    board.add_argument("--out", required=True, type=Path)
    for sub in (preview, board):
        sub.add_argument("--sizes", nargs="+", type=int, default=[65536, 4194304, 16777216])
        sub.add_argument("--slots", nargs="+", type=int, default=[1, 2])
        sub.add_argument("--blocks", nargs="+", type=int)
        sub.add_argument("--batches", type=int, default=20)
        sub.add_argument("--repeats", type=int, default=32)
        sub.add_argument("--warmup", type=int, default=4)
    report = subs.add_parser("report", help="校验并重算已保存的原始数据")
    report.add_argument("files", nargs="+", type=Path, help="多份实板记录会触发跨轮复核")
    simulated = subs.add_parser("demo", help="离线模拟，无硬件证据效力")
    simulated.add_argument("--out", type=Path)
    for sub in (report, board, simulated):
        sub.add_argument("--json", action="store_true", help="以 JSON 输出统计摘要")
    args = parser.parse_args()
    try:
        if args.action == "plan":
            jobs, protocol = schedule(args, args.aiv)
            print(json.dumps(dict(protocol=protocol, points=len(jobs), aiv=args.aiv,
                                  max_device_bytes=max(j.allocation for j in jobs),
                                  jobs=[j.name for j in jobs]), indent=2))
            return
        if args.action == "report":
            databases = [read_case(path) for path in args.files]
            result = summarize(databases[0]) if len(databases) == 1 else compare(databases)
        else:
            db = demo() if args.action == "demo" else collect(args)
            result = summarize(db)
        if getattr(args, "out", None):
            args.out.parent.mkdir(exist_ok=True, parents=True)
            with args.out.open("x", encoding="utf-8") as f:
                json.dump(db, f, ensure_ascii=False, allow_nan=False, indent=2)
                f.write("\n")
        if args.json:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        else:
            show(result)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, subprocess.SubprocessError) as error:
        parser.error(f"未生成有效的标定结果。{error}")


if __name__ == "__main__":
    main()
