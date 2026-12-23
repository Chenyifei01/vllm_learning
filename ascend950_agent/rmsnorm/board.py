"""Explicit Linux/Ascend hardware adapter. No SSH, driver changes or setup."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..calibrate import FLAGS, read_device
from ..evaluator import context_id, median_interval, positive, require
from ..msopprof_reader import read_profile
from .golden import COLS, compare, generate, golden
from .policy import (REPEATS, VARIANTS, WARMUP, decide, freeze, plan, rivals_for,
                     schedule, search)


HERE = Path(__file__).resolve().parent
METRICS = "PipeUtilization,Memory,L2Cache"


def checked_command(work, out, command, label):
    """Only retry a failed ACL selection before any device work was reported."""
    for attempt in range(3):
        p = subprocess.run(command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace", timeout=300)
        # Do not resample a partially completed measurement or a profiling run.
        retry = (p.returncode == 1 and command[0].startswith("./") and attempt < 2 and
                 p.stdout.strip() == "aclrtSetDevice(0) failed, ACL code 507033")
        name = f"{label}.init-{attempt + 1}" if retry else label
        (out / f"{name}.log").write_text(p.stdout, encoding="utf-8")
        if retry:
            time.sleep(4 * (attempt + 1))
            continue
        require(not p.returncode, f"{label} 退出码 {p.returncode}，详见 {label}.log\n{p.stdout[-450:]}")
        return p.stdout


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def digest(*files):
    h = hashlib.sha256()
    for file in files:
        with file.open("rb") as f:
            for buf in iter(lambda: f.read(1 << 20), b""):
                h.update(buf)
    return h.hexdigest()


def parse(text, rows, jobs, cores):
    blocks = min(rows, cores)
    ends = [line for line in text.splitlines() if line.startswith("DONE ")]
    require(ends == [f"DONE {rows} {blocks} {len(jobs)}"], "任务未完成或分块与实际设备不符")
    batches = [l.split() for l in text.splitlines() if l.startswith("BATCH ")]
    expected = [(j, v, n) for j, (v, n, _) in enumerate(jobs) if n]
    require(len(batches) == len(expected), "采样批次不完整")
    samples = []
    for parts, job in zip(batches, expected):
        require(len(parts) == 5 and tuple(map(int, parts[1:4])) == job, "采样顺序或版本错误")
        us = float(parts[4]) * 1000 / job[2]
        require(positive(us), "无效事件计时")
        samples.append(us)
    return samples


def vs_original(pairs):
    """A descriptive paired comparison. Stop decisions use judge's joint intervals."""
    return dict(control_us=median_interval([b for _, b in pairs]),
                winner_us=median_interval([a for a, _ in pairs]),
                reduction=median_interval([1 - a / b for a, b in pairs]))


class Session:
    def __init__(self, args, work):
        self.args, self.work, self.out = args, work, args.out
        self.meta = None
        self.verified = {}
        self.oracle = digest(HERE / "golden.py")
        compiler = shutil.which("bisheng")
        require(compiler and shutil.which("msopprof"), "需在同一 CANN 环境加载 bisheng 和 msopprof")
        cpp = HERE / "runner.asc"
        self.command([compiler, str(cpp), *FLAGS, "-o", "rms950"], "build")
        self.build = digest(work / "rms950")
        save(self.out / "manifest.json", dict(
            created=datetime.now(timezone.utc).isoformat(), compiler_flags=FLAGS,
            kernel_sources=digest(cpp, HERE / "kernel.h", HERE.parent / "bench" / "acl_backend.h"),
            binary=self.build, golden=self.oracle, numpy=np.__version__, seed=args.seed,
            rows=args.rows, batches=args.batches, counter_check="gm-to-ub-v1",
            policy=digest(HERE / "policy.py", HERE / "board.py", HERE.parent / "evaluator.py",
                          HERE.parent / "judge.py", HERE.parent / "msopprof_reader.py")))

    def command(self, command, label):
        return checked_command(self.work, self.out, command, label)

    def prepare(self, rows, seed):
        self.rows, self.seed = rows, seed
        x, gamma = generate(rows, seed)
        self.expected = golden(x, gamma)
        files = self.work / "x.bin", self.work / "gamma.bin"
        x.tofile(files[0])
        gamma.tofile(files[1])
        self.inputs = digest(*files)

    def execute(self, jobs, label, profile=False):
        print(f"{label}  rows={self.rows}  jobs={len(jobs)}", file=sys.stderr, flush=True)
        command = ["./rms950"]
        if profile:
            require(len(jobs) == 1 and not jobs[0][1], "只采集一次启动")
            command = ["msopprof", "--aic-metrics", METRICS, "--launch-count", "1",
                       "--output", label, *command]
        for v, count, _ in jobs:
            if not count:
                (self.work / f"y{v}.bin").unlink(missing_ok=True)
        text = f"{self.rows} {len(jobs)}\n" + "".join(f"{v} {r} {w}\n" for v, r, w in jobs)
        (self.work / "jobs.txt").write_text(text, encoding="ascii")
        stdout = self.command(command, label)
        meta = read_device(stdout, self.args)
        require(self.meta is None or meta == self.meta, "设备、SKU 或 AIV 数发生变化")
        self.meta = meta
        return parse(stdout, self.rows, jobs, meta["aiv"])

    def check(self, v):
        path = self.work / f"y{v}.bin"
        require(path.stat().st_size == self.rows * COLS * 4, "输出字节数错误")
        arr = np.fromfile(path, dtype=np.float32)
        require(arr.size == self.rows * COLS, "输出长度错误")
        return compare(arr.reshape(self.rows, COLS), self.expected)

    def verify(self, label, variants):
        jobs = [(i, 0, 0) for i in variants]
        self.execute(jobs, label)
        results = {i: self.check(i) for i in variants}
        save(self.out / f"{label}.json", dict(rows=self.rows, seed=self.seed, inputs=self.inputs,
                                             guards_intact=True, variants=results))
        for v, result in results.items():
            self.verified[v] = self.verified.get(v, True) and result["passed"]
        require(all(self.verified.values()), f"有候选未通过精度验收，详见 {label}.json")

    def profile(self, v):
        label = f"profile-v{v}"
        self.execute([(v, 0, 0)], label, profile=True)
        require(self.check(v)["passed"], f"v{v} 采集复核失败")
        root = self.work / label
        csvs = list(root.rglob("OpBasicInfo*.csv"))
        require(len(csvs) == 1, f"需要唯一的单次采集目录，找到 {len(csvs)} 份记录")
        dest = self.out / label
        dest.mkdir()
        for table in ("OpBasicInfo", "Memory", "PipeUtilization", "L2Cache"):
            files = list(csvs[0].parent.glob(table + "*.csv"))
            matches = [p for p in files if p.stem.split("_")[0] == table]
            require(len(matches) == 1, f"需要唯一的 {table} 表")
            shutil.copyfile(matches[0], dest / matches[0].name)
        result = read_profile(dest)
        save(dest / "launch.json", dict(variant=v, inputs=self.inputs, rows=self.rows,
                                        hardware=self.meta, binary=self.build, metrics=METRICS,
                                        verified=True, diagnostic=result))
        return result

    def measure(self, groups, label, key=None):
        jobs = [(i, REPEATS, WARMUP) for group in groups for i in group]
        samples = self.execute(jobs, label)
        save(self.out / f"{label}.json", dict(context_id=key, groups=groups, samples_us=samples,
                                              inputs=self.inputs, binary=self.build,
                                              repeats=REPEATS, warmup=WARMUP))
        return samples


def collect(args):
    require(args.device != "simulated" and 20 <= args.batches <= 128, "设备标签或批次不合法")
    require(0 <= args.seed < 2**32, "seed 需为非负的 32 位整数")
    plan(args.rows, 1)
    args.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as work:
        s = Session(args, Path(work))
        all_versions = list(range(len(VARIANTS)))
        # Discover the actual stream limit via the first verified launch.
        s.prepare(1, args.seed + 1)
        s.verify("single", all_versions)
        save(s.out / "hardware.json", s.meta)
        s.prepare(s.meta["aiv"] * 2 + 1, args.seed + 2)
        s.verify("tail", all_versions)
        spec = plan(args.rows, s.meta["aiv"])
        save(s.out / "plan.json", spec)
        s.prepare(args.rows, args.seed)
        s.verify("target", all_versions)
        selection = search(s.profile, s.measure, spec)
        save(s.out / "selection.json", selection)
        v = selection["winner"]
        rivals = rivals_for(v)
        groups = schedule(v, rivals, args.batches, args.seed + 3, True)
        frozen = freeze(v, args.rows, s.meta, s.build, s.inputs, s.oracle)
        key = context_id(frozen)
        save(s.out / "frozen.json", dict(case=frozen, context_id=key, groups=groups))
        s.verify("final", [v, *rivals])
        save(s.out / "verification.json", dict(context_id=key, results=s.verified,
                                               files=["single.json", "tail.json", "target.json", "final.json"]))
        samples = s.measure(groups, "holdout", key)
        case, report, original = decide(frozen, v, groups, samples, s.verified, "holdout.json")
        save(s.out / "case.json", case)
        save(s.out / "judge.json", report)
        # v0 vs the winner can involve multiple changes. This contrast cannot
        # stand in for a missing neighbor when testing local convergence.
        if original:
            save(s.out / "vs-original.json", vs_original(original))
        return report
