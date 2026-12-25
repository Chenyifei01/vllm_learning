"""Check paired msprof samples and report device latency and logical bandwidth.

Reads only CSV, without importing torch or any accelerator runtime.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def load(path):
    groups = defaultdict(lambda: defaultdict(dict))
    with path.open(newline="") as data:
        for line, row in enumerate(csv.DictReader(data), 2):
            m, k = int(row["rows"]), int(row["width"])
            direction = row["direction"]
            key = m, k, direction, row["target"], int(row["vector_cores"])
            name = row["version"]
            idx = int(row["pass"]), int(row["round"])
            us = float(row["latency_us"])
            slots, repeats = int(row["input_slots"]), int(row["repeats"])
            count = int(row["kernels_per_call"])
            if (
                min(m, k, *idx, key[-1], count) <= 0
                or k % 2
                or direction not in ("pack", "unpack")
                or not name
                or idx in groups[key][name]
                or not math.isfinite(us)
                or us <= 0
                or slots * m * (k // 2 if direction == "unpack" else k) < 512 * 2**20
                or repeats < slots
                or int(row["launches"]) != count * repeats
                or int(row["seq_gaps"]) != 0
                or (name != "V0" and count != 1)
            ):
                raise ValueError(f"Invalid or duplicate measurement at {path}:{line}")
            groups[key][name][idx] = row
    if not groups:
        raise ValueError(f"Empty data: {path}")
    return groups


def validate(key, versions):
    first = next(iter(versions.values()))
    passes, rounds = map(max, zip(*first, strict=True))
    expected = {(p, r) for p in range(1, passes + 1) for r in range(1, rounds + 1)}
    if any(series.keys() != expected for series in versions.values()):
        raise ValueError(f"Missing paired rounds for {key}")
    if (
        len(
            {
                (row["input_slots"], row["repeats"])
                for series in versions.values()
                for row in series.values()
            }
        )
        != 1
    ):
        raise ValueError(f"Mismatched input rotation or repeats for {key}")
    for i, (name, series) in enumerate(versions.items(), 1):
        if len({row["kernels_per_call"] for row in series.values()}) != 1:
            raise ValueError(f"Variable launch count for {key}, {name}")
        for (p, r), row in series.items():
            pos = len(versions) + 1 - i if (p + r) % 2 else i
            if int(row["position"]) != pos:
                raise ValueError(
                    f"Expected alternating order for {key}, {name}, {p}/{r}"
                )
    return passes, rounds


def compare(times, base, passes, rounds):
    # Positive means less time than the matched reference round.
    gains = [
        [100 * (1 - times[p, r] / base[p, r]) for r in range(1, rounds + 1)]
        for p in range(1, passes + 1)
    ]
    rates = [median(g) for g in gains]
    wins = [sum(x >= 1 for x in g) for g in gains]
    losses = [sum(x <= -1 for x in g) for g in gains]
    if passes < 2 or rounds < 7:
        verdict = "screening"
    elif min(rates) >= 1 and min(wins) >= 5:
        verdict = "faster"
    elif max(rates) <= -1 and min(losses) >= 5:
        verdict = "slower"
    else:
        verdict = "inconclusive"
    return rates, wins, losses, verdict


def summarize(path, baseline=None):
    for key, versions in load(path).items():
        m, k, direction, target, cores = key
        passes, rounds = validate(key, versions)
        ref = baseline or next(iter(versions))
        if ref not in versions:
            raise ValueError(f"No baseline {ref} for {key}")
        times = {
            name: {idx: float(row["latency_us"]) for idx, row in series.items()}
            for name, series in versions.items()
        }
        med = {name: median(ts.values()) for name, ts in times.items()}
        size = m * k * 3 // 2
        for name, ts in times.items():
            series = versions[name]
            us = med[name]
            rates, wins, losses, verdict = compare(ts, times[ref], passes, rounds)
            gb_s = size / (us * 1000)
            yield {
                "rows": m,
                "width": k,
                "direction": direction,
                "target": target,
                "vector_cores": cores,
                "version": name,
                "baseline": ref,
                "passes": passes,
                "rounds": rounds,
                "kernels_per_call": series[1, 1]["kernels_per_call"],
                "launches": sum(int(row["launches"]) for row in series.values()),
                "logical_bytes": size,
                "min_4TBs_us": size / 4e6,
                "median_us": us,
                "min_us": min(ts.values()),
                "max_us": max(ts.values()),
                "logical_GB_s": gb_s,
                "logical_TB_s": gb_s / 1000,
                "utilization_pct": gb_s / 40,
                "baseline_us": med[ref],
                "speedup": med[ref] / us,
                "vs_V0": med["V0"] / us if "V0" in med else "",
                "vs_V1": med["V1"] / us if "V1" in med else "",
                "gain_pct": " / ".join(f"{rate:+.4f}" for rate in rates),
                "wins": " / ".join(map(str, wins)),
                "losses": " / ".join(map(str, losses)),
                "verdict": "baseline" if name == ref else verdict,
                **{
                    f"median_{pipe}": median(
                        float(row[pipe]) for row in series.values()
                    )
                    for pipe in ("aiv_cycles", "vec", "scalar", "mte2", "mte3")
                },
            }


def markdown(rows):
    print(
        "| 方向 | 逻辑形状 | 版本 | 核函数数 | 中位数 µs | 范围 µs | GB/s | 4 TB/s 利用率 | 基线 | 加速比 | 配对降幅 % | 达标轮数 | 结论 |"
    )
    print(
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |"
    )
    for r in rows:
        print(
            f"| {r['direction']} | {r['rows']} × {r['width']} | {r['version']} | "
            f"{r['kernels_per_call']} | {r['median_us']:.4f} | {r['min_us']:.4f}–{r['max_us']:.4f} | "
            f"{r['logical_GB_s']:.2f} | {r['utilization_pct']:.2f}% | {r['baseline']} | "
            f"{r['speedup']:.3f}× | {r['gain_pct']} | {r['wins']} | {r['verdict']} |"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--baseline", help="Defaults to the first version")
    parser.add_argument(
        "--output", type=Path, help="Write a new CSV with full statistics"
    )
    args = parser.parse_args()
    rows = list(summarize(args.path, args.baseline))
    if args.output:
        with args.output.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    markdown(rows)


if __name__ == "__main__":
    main()
