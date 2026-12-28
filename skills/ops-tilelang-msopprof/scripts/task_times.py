#!/usr/bin/env python3
"""Read one msopprof capture of fixed, serial task sequences on one device.

For each shape (e.g. 32x64), the runner must print these markers in order:
    print("Capture", mode, *shape, flush=True)
    # Run exactly rounds calls, synchronize and check all results.
    print("Verified", mode, *shape, rounds, flush=True)
Provide the complete combined stdout/stderr log. Times exclude launch gaps.
"""

import argparse
import csv
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median
from typing import NamedTuple

START = re.compile(r"\[[^]]+\] \[(\d+)\] \[[^]]+\] \[INFO\] Start profiling on device (\d+), kernel: (\S+)")


class Task(NamedTuple):
    us: float
    signature: tuple
    current: int
    rated: int


def check(ok, message):
    if not ok:
        raise ValueError(message)


def launches(args, root):
    log = args.log.read_text(encoding="utf-8")
    check(
        not re.search(r"\[(ERROR|FATAL)\]|Traceback \(most recent call last\)", log), "capture log has errors"
    )
    saved = re.findall(r"Profiling results saved in (.+)", log)
    check(
        len(saved) == 1 and Path(saved[0]).name == root.name and "Profiling data parse finished." in log,
        "incomplete log or wrong OPPROF directory",
    )
    events = iter(
        line.strip()
        for line in log.splitlines()
        if line.startswith(("Capture ", "Verified ")) or "Start profiling on device" in line
    )
    for shape in args.shapes:
        label = f"{args.mode} {shape.replace('x', ' ')}"
        check(next(events, None) == f"Capture {label}", f"missing or misplaced Capture {label}")
        for i in range(args.rounds * args.tasks):
            match = START.fullmatch(next(events, ""))
            check(match, f"{shape}: missing or malformed launch {i + 1}")
            pid, device, name = match.groups()
            kernel = args.kernels[i % args.tasks]
            ok = name.startswith(kernel[:-1]) if kernel.endswith("*") else name == kernel
            check(ok, f"{shape}: launch {i + 1} expected {kernel}, got {name}")
            yield pid, device, name
        check(
            next(events, None) == f"Verified {label} {args.rounds}",
            f"wrong count or missing Verified {label}",
        )
    check(next(events, None) is None, "unexpected extra capture events")


def read_task(folder, pid, device, name):
    paths = list(folder.glob("OpBasicInfo*.csv"))
    check(len(paths) == 1, f"expected one task CSV in {folder}")
    with paths[0].open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        rows = list(reader)
    check(
        len(rows) == 1
        and None not in rows[0]
        and None not in rows[0].values()
        and len(reader.fieldnames) == len(rows[0]),
        f"malformed task CSV in {folder}",
    )
    row = {k: v.strip() for k, v in rows[0].items()}
    check(
        (row["Pid"], row["Device Id"], row["Op Name"]) == (pid, device, name),
        f"CSV/log identity mismatch in {folder}",
    )
    us, blocks = float(row["Task Duration(us)"]), int(row["Block Dim"])
    check(0 < us < math.inf and blocks > 0 and row["Op Type"], f"invalid task in {folder}")
    for key in ("Current Freq", "Rated Freq"):
        check(row.get(key, "").isdigit() and int(row[key]) > 0, f"cannot verify {key} in {folder}")
    signature = (name, row["Op Type"], blocks, row.get("Mix Block Dim"))
    return Task(us, signature, int(row["Current Freq"]), int(row["Rated Freq"]))


def summarize(args):
    roots = [args.root] if args.root.name.startswith("OPPROF_") else list(args.root.glob("OPPROF_*"))
    check(len(roots) == 1 and roots[0].is_dir(), "expected one OPPROF directory")
    root = roots[0]
    order = list(launches(args, root))
    check(len({pair[:2] for pair in order}) == 1 and int(order[0][0]) > 0, "invalid or mixed PID/device")
    folders = [p for pat in ("*/*", "device*/*/*") for p in root.glob(pat) if p.is_dir() and p.name.isdigit()]
    check(len({p.parent.parent for p in folders}) == 1, "missing tasks or mixed directory layouts/devices")
    paths = {(p.parent.name, p.name): p for p in folders}
    check(len(paths) == len(folders) == len(order), f"expected {len(order)} unique tasks, found {len(paths)}")
    # Different profiler versions number tasks globally or independently per full kernel name.
    global_ids = len({p.name for p in folders}) == len(order)
    counts, tasks = Counter(), []
    for index, (pid, device, name) in enumerate(order):
        task_id = index if global_ids else counts[name]
        folder = paths.pop((name, str(task_id)), None)
        check(folder, f"missing or out-of-order task {name}/{task_id}")
        counts[name] += 1
        tasks.append(read_task(folder, pid, device, name))
    freqs = Counter(t.current for t in tasks)
    rated = tasks[0].rated
    check(all(t.rated == rated for t in tasks), "inconsistent Rated Freq")
    off = len(tasks) - freqs[rated]
    info = f"device={device} pid={pid} tasks={len(tasks)} rated={rated} current_counts={dict(sorted(freqs.items()))}"
    if off:
        info = f"WARNING: diagnostic only, {off} off-rated tasks retained. {info}"
        check(args.allow_off_rated, f"{info} (use --allow-off-rated for diagnostics)")
    results = []
    for i, shape in enumerate(args.shapes):
        size = args.rounds * args.tasks
        group = tasks[i * size : (i + 1) * size]
        calls = [group[j : j + args.tasks] for j in range(0, size, args.tasks)]
        signatures = {tuple(t.signature for t in call) for call in calls}
        check(len(signatures) == 1, f"{shape}: kernel names, types or block dimensions changed between calls")
        totals = [math.fsum(t.us for t in call) for call in calls]
        us = median(totals)
        check(math.isfinite(us), f"{shape}: invalid median")
        row = [shape, args.rounds, sum(t.current != rated for t in group), f"{us:.7f}"]
        if args.bytes:
            bandwidth = args.bytes[i] / us / 1e6
            check(math.isfinite(bandwidth), f"{shape}: invalid bandwidth")
            row.append(f"{bandwidth:.6f}")
        row.append(",".join(f"{v:.6f}" for v in totals))
        results.append(row)
    print(info)
    print(
        "shape",
        "calls",
        "off_rated_tasks",
        "median_us",
        *(["effective_TB_s"] if args.bytes else []),
        "call_totals_us",
        sep="\t",
    )
    for row in results:
        print(*row, sep="\t")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("root", type=Path, help="OPPROF_* directory or its parent")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--mode", required=True, help="mode token used in Capture and Verified")
    parser.add_argument("--shapes", nargs="+", required=True, help="capture order, e.g. 32x64 64x128")
    parser.add_argument("--rounds", type=int, required=True, help="consecutive calls per shape")
    parser.add_argument("--tasks", type=int, required=True, help="serial tasks per call")
    parser.add_argument("--kernels", nargs="+", required=True, help="ordered exact names or quoted 'prefix*'")
    parser.add_argument("--bytes", type=int, nargs="+", help="logical bytes per call, one value per shape")
    parser.add_argument(
        "--allow-off-rated", action="store_true", help="retain off-rated tasks for diagnostics only"
    )
    args = parser.parse_args()
    try:
        check(
            args.rounds > 0 and args.tasks == len(args.kernels),
            "need positive rounds and one kernel per task",
        )
        check(all(re.fullmatch(r"[^*\s]+\*?", k) for k in args.kernels), "invalid kernel pattern")
        check(all(re.fullmatch(r"\d+(x\d+)*", s) for s in args.shapes), "invalid shape")
        check(
            not args.bytes or (len(args.bytes) == len(args.shapes) and min(args.bytes) > 0),
            "need one positive byte count per shape",
        )
        summarize(args)
    except (OSError, ValueError, OverflowError, csv.Error, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
