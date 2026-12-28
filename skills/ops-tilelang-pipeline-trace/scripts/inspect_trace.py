#!/usr/bin/env python3
"""Read-only msopprof PipeTimeline inspection for Ascend AIV and AIC traces."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

# SCALAR contributes to the visible span, never to the compute/transfer ratio.
LANES = {"aiv": ("VECTOR", "MTE2", "MTE3"), "aic": ("CUBE", "MTE1", "MTE2", "FIXP")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def union(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def intersect(a, b):
    # Inputs are sorted, disjoint unions. Count each instant at most once.
    i = j = 0
    result = []
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if end > start:
            result.append((start, end))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return result


def length(spans):
    return math.fsum(b - a for a, b in spans)


def read_basic(folder, args, notes):
    files = list(folder.glob("OpBasicInfo*.csv"))
    if not files:
        notes.append("没有同目录 OpBasicInfo，限离线分析，不能确认任务与跨度")
        return None
    require(len(files) == 1, "同目录有多份 OpBasicInfo，需明确一一对应")
    with files[0].open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        rows = list(reader)
    require(len(rows) == 1, "需要单任务 OpBasicInfo")
    require(
        None not in rows[0] and None not in rows[0].values() and len(reader.fieldnames) == len(rows[0]),
        "OpBasicInfo 字段错位或重复",
    )
    row = {k: v.strip() for k, v in rows[0].items()}
    op, blocks = row["Op Name"], int(row["Block Dim"])
    duration = float(row["Task Duration(us)"])
    require(op and blocks > 0 and math.isfinite(duration) and duration > 0, "任务信息无效")
    require(not args.kernel or args.kernel == op, "kernel 与目标不符")
    require(args.blocks is None or args.blocks == blocks, "Block Dim 与目标不符")
    if not args.kernel:
        notes.append("未指定 --kernel 核对目标")
    freq, rated = row.get("Current Freq"), row.get("Rated Freq")
    if not freq or not freq.isdigit() or int(freq) <= 0 or freq != rated:
        notes.append("频率缺失或偏离额定值，复查采集条件")
    if not row.get("Device Id", "").isdigit() or not row.get("Pid", "").isdigit() or int(row["Pid"]) <= 0:
        notes.append("需补查设备和进程")
    if not row.get("Op Type"):
        notes.append("需补查任务类型")
    return dict(
        kernel=op,
        type=row.get("Op Type"),
        blocks=blocks,
        task_us=duration,
        device=row.get("Device Id"),
        pid=row.get("Pid"),
        freq=freq,
        rated=rated,
    )


def read_events(events, notes):
    by_kind = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    counts, ignored = Counter(), Counter()
    for n, event in enumerate(events):
        require(isinstance(event, dict), f"第 {n} 个事件无效")
        if event.get("ph") == "M" or str(event.get("name", "")).startswith("MarkStamp"):
            ignored["metadata_or_stamp"] += 1
            continue
        pid, lane = event.get("pid"), event.get("tid")
        require(isinstance(pid, str) and isinstance(lane, str), f"第 {n} 个事件缺少 PipeTimeline 核或轨道")
        match = re.fullmatch(r"core\d+\.(veccore\d+|cubecore\d*)", pid)
        require(match and event.get("ph") == "X", f"第 {n} 个事件不是支持的 AIV/AIC 完整区间")
        kind = "aiv" if "veccore" in pid else "aic"
        if lane not in (*LANES[kind], "SCALAR") or event.get("name") != lane:
            ignored["unsupported_lane"] += 1
            continue
        start, dur = event.get("ts"), event.get("dur")
        require(
            all(type(x) in (int, float) and math.isfinite(x) for x in (start, dur))
            and dur > 0
            and math.isfinite(start + dur)
            and start + dur > start,
            f"第 {n} 个事件时间戳或时长无效",
        )
        by_kind[kind][pid][lane].append((start, start + dur))
        counts[lane] += 1
    require(by_kind, "没有可用流水区间")
    if ignored["unsupported_lane"]:
        notes.append("含未支持的轨道或名称，不能据此评估全部流水")
    return by_kind, counts, ignored


def summarize(kind, cores, basic, notes):
    compute, *transfers = LANES[kind]
    missing, spans, busy, hidden, gaps, windows = {}, {}, [], [], {}, {}
    for pid, lanes in cores.items():
        absent = sorted({compute, *transfers, "SCALAR"}.difference(lanes))
        if absent:
            missing[pid] = absent
        active = union(t for lane in lanes.values() for t in lane)
        spans[pid] = active[-1][1] - active[0][0]
        gaps[pid] = max((y[0] - x[1] for x, y in zip(active, active[1:])), default=0)
        comp = union(lanes.get(compute, ()))
        move = union(t for name in transfers for t in lanes.get(name, ()))
        overlap = intersect(comp, move)
        busy.append(length(comp))
        hidden.append(length(overlap))
        if kind == "aiv":
            windows[pid] = intersect(
                intersect(comp, union(lanes.get("MTE2", ()))), union(lanes.get("MTE3", ()))
            )
    mid, longest = median(spans.values()), max(spans.values())
    rep = min(cores, key=lambda key: (round(abs(spans[key] - mid), 9), key))
    result = dict(
        sampled_cores=len(cores),
        missing=missing,
        span_us_min_median_max=[min(spans.values()), mid, longest],
    )
    short = {pid: span for pid, span in spans.items() if span < 0.8 * longest}
    if short:
        result["short_spans_us"] = short
        notes.append(f"{kind} 核间跨度差异大，核对负载分布、尾块或局部截断")
    if basic:
        ratio = longest / basic["task_us"]
        result["longest_span_over_task"] = ratio
        if ratio < 0.8 or ratio > 1.05:
            notes.append(f"{kind} 最长跨度与同次任务时长差异较大，排查截断、分阶段工作或单位")
    if missing:
        notes.append(f"{kind} 有缺失轨道，不计算重叠率")
    else:
        result.update(
            representative=rep,
            representative_span_us=spans[rep],
            representative_max_visible_gap_us=gaps[rep],
            compute=compute,
            transfers=transfers,
            compute_us_sum=math.fsum(busy),
            overlap_us_sum=math.fsum(hidden),
            overlap_fraction=math.fsum(hidden) / math.fsum(busy),
        )
        if kind == "aiv":
            result["representative_longest_three_way_us"] = max(
                windows[rep], key=lambda p: p[1] - p[0], default=None
            )
    return result


def inspect(path, args):
    raw = path.read_bytes()
    data = json.loads(raw)
    require(
        isinstance(data, dict)
        and data.get("profilingType") == "op"
        and isinstance(data.get("traceEvents"), list),
        "需要 msopprof PipeTimeline 原始对象",
    )
    notes = []
    basic = read_basic(path.parent, args, notes)
    groups, counts, ignored = read_events(data["traceEvents"], notes)
    for kind in LANES:
        expected = getattr(args, kind)
        if expected is not None:
            require(len(groups.get(kind, {})) == expected, f"{kind} 采样核数与预期不符")
    if basic and "mix" in str(basic["type"]).lower() and set(groups) != set(LANES):
        notes.append("混合任务缺少一类核，需检查采样")
    if basic and str(basic["type"]).lower() in ("vector", "cube"):
        require(
            set(groups) == ({"aiv"} if basic["type"].lower() == "vector" else {"aic"}), "核类型与任务不符"
        )
    summary = {k: summarize(k, cores, basic, notes) for k, cores in groups.items()}
    return dict(
        file=str(path),
        sha256=hashlib.sha256(raw).hexdigest(),
        basic=basic,
        intervals=sum(counts.values()),
        lanes=counts,
        ignored=ignored,
        groups=summary,
        status="review" if notes else "candidate",
        notes=notes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="trace.json files, assessed independently")
    parser.add_argument("--kernel", help="expected Op Name (exact)")
    parser.add_argument("--blocks", type=int, help="expected Block Dim")
    for k in LANES:
        parser.add_argument("--" + k, type=int, help=f"expected sampled {k.upper()} count")
    args = parser.parse_args()
    rc = 0
    for path in args.paths:
        try:
            result = inspect(path, args)
            if result["notes"]:
                rc = max(rc, 1)
        except (ValueError, OSError, TypeError, KeyError, OverflowError, csv.Error) as error:
            result = dict(file=str(path), status="invalid", error=str(error))
            rc = 2
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return rc


if __name__ == "__main__":
    sys.exit(main())
