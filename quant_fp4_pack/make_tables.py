"""Render the complete, paired Ascend FP4 measurements as a Markdown report."""

import argparse
import math
from pathlib import Path

from summarize import load, summarize

# Keep the expected coverage independent of the benchmark under test.
# This also allows offline reporting without importing torch.
MAIN = [
    (8192, 8192),
    (4096, 4096),
    (2048, 16384),
    (4096, 1024),
    (1024, 32768),
    (65536, 128),
    (65536, 256),
    (32, 4096),
    (1024, 8194),
    (1, 16777216),
]
SHAPES = MAIN + [(256, 1024), (8192, 512), (2048, 2048)]
DIRECTIONS = ("pack", "unpack")
VERSIONS = ("V0", "V1", "V2", "V3", "V4", "V5", "current")
BASELINES = ("V4", "V5")
PIPE = {"mte2": "MTE2", "vec": "Vector", "mte3": "MTE3", "scalar": "Scalar"}
VERDICT = {"faster": "提速", "slower": "退化", "inconclusive": "未达门槛"}


def checked_data(path):
    groups = load(path)
    configs = {(target, cores) for *_, target, cores in groups}
    if len(configs) != 1 or any(not name for name, _ in configs):
        raise ValueError(f"Mixed targets or core counts: {configs}")
    target, cores = next(iter(configs))
    wanted = {(m, k, op, target, cores) for m, k in SHAPES for op in DIRECTIONS}
    if groups.keys() != wanted:
        raise ValueError(f"Missing or unexpected cases: {wanted ^ groups.keys()}")
    indices = {(p, r) for p in (1, 2) for r in range(1, 8)}
    for key, series in groups.items():
        if series.keys() != set(VERSIONS):
            raise ValueError(f"Missing or unexpected versions at {key}: {list(series)}")
        for name, samples in series.items():
            if samples.keys() != indices:
                raise ValueError(
                    f"Expected two passes of seven rounds at {key}, {name}"
                )
            for index, row in samples.items():
                counters = [float(row[field]) for field in ("aiv_cycles", *PIPE)]
                if (
                    int(row["repeats"]) < 40
                    or counters[0] <= 0
                    or any(not math.isfinite(v) or v < 0 for v in counters)
                ):
                    raise ValueError(
                        f"Invalid counters or repeats at {key}, {name}, {index}"
                    )
    # Reuse the paired-order, latency and launch checks and the same statistics.
    data = {}
    paired = {}
    for baseline in BASELINES:
        for row in summarize(path, baseline=baseline):
            shape = row["rows"], row["width"]
            op = row["direction"]
            if baseline == "V5":
                data[shape, op, row["version"]] = row
            if row["version"] == "current":
                paired[shape, op, baseline] = row
    return target, cores, data, paired


def label(shape):
    return f"{shape[0]} × {shape[1]}"


def line(*cells):
    print("| " + " | ".join(map(str, cells)) + " |")


def table(*columns):
    print()
    line(*columns)
    line("---", *(["---:"] * (len(columns) - 1)))


def totals(data):
    print("\n## 每个形状调用一次的合计\n")
    print(
        "主集含前 10 个形状，全量再加 3 个模型形状。每个形状按一次调用计，"
        "双向合计为每个形状各打包、解包一次。合计时延取各组中位数之和，"
        "合计带宽用总逻辑字节数除以总时延。小张量和大张量的利用率不能直接平均。"
    )
    totals_by_case = []
    table("合计 µs", *VERSIONS[:-1], "最终")
    for title, shapes in (("主集", MAIN), ("全量", SHAPES)):
        for op, directions in (
            ("Pack", ("pack",)),
            ("Unpack", ("unpack",)),
            ("双向", DIRECTIONS),
        ):
            cases = [(s, d) for s in shapes for d in directions]
            size = sum(data[s, d, "current"]["logical_bytes"] for s, d in cases)
            times = {
                v: sum(data[s, d, v]["median_us"] for s, d in cases) for v in VERSIONS
            }
            name = f"{title} {op}"
            line(name, *(f"{times[v]:.4f}" for v in VERSIONS))
            totals_by_case.append((name, size, times))

    table("范围", "逻辑字节", "最终 GB/s", "最终 TB/s", "利用率", "相对 V0", "相对 V1")
    for name, size, times in totals_by_case:
        us = times["current"]
        gbps = size / us / 1000
        line(
            name,
            f"{size:,}",
            f"{gbps:.2f}",
            f"{gbps / 1000:.4f}",
            f"{gbps / 40:.2f}%",
            f"{times['V0'] / us:.2f}×",
            f"{times['V1'] / us:.2f}×",
        )


def traffic(data):
    print("\n## 一次调用读写多少数据\n")
    print(
        "形状均按展开后的编码数 N 表示。Pack 读 N 字节、写 N/2 字节，Unpack 的读写量对调。"
        "两者的逻辑访问量都是 1.5N 字节。以十进制 4 TB/s 计算，理想时延为 "
        "`1.5N / 4,000,000` µs。该模型只计输入和输出，不计中间结果、缓存替换或协议流量。"
    )
    table(
        "逻辑形状",
        "Pack 读 / Unpack 写 B",
        "Pack 写 / Unpack 读 B",
        "合计 B",
        "理想 µs",
    )
    for shape in SHAPES:
        n = math.prod(shape)
        row = data[shape, "pack", "current"]
        line(
            label(shape),
            f"{n:,}",
            f"{n // 2:,}",
            f"{row['logical_bytes']:,}",
            f"{row['min_4TBs_us']:.6f}",
        )
    print("\n## 实际发射次数\n")
    print(
        "表中成对数值按 Pack / Unpack 排列。V1 至 V5 以及最终版每次调用均发射 1 个 AIV 核函数。"
        "计时发射总数覆盖两次实验的 14 轮，排除编译、预热和用于核对 V0 发射数的探测。"
    )
    table("逻辑形状", "V0 每次", "最终每次", "V0 计时发射总数", "最终计时发射总数")
    for shape in SHAPES:
        cells = [
            " / ".join(f"{int(data[shape, d, v][field]):,}" for d in DIRECTIONS)
            for field in ("kernels_per_call", "launches")
            for v in ("V0", "current")
        ]
        line(label(shape), *cells)
    launches = sum(row["launches"] for row in data.values())
    print(f"\n全部七个版本共计 {launches:,} 次计时发射。")


def direction_tables(data, paired, op):
    title = "Pack" if op == "pack" else "Unpack"
    final = {shape: data[shape, op, "current"] for shape in SHAPES}
    print(f"\n## {title}\n\n### 各版本设备时延中位数（µs）")
    table("逻辑形状", *VERSIONS[:-1], "最终")
    for shape in SHAPES:
        line(
            label(shape), *(f"{data[shape, op, v]['median_us']:.4f}" for v in VERSIONS)
        )
    print("\n### 最终版波动、带宽与加速比\n")
    print(
        "范围是 14 个轮均值中的最小值和最大值。有效带宽为 `1.5N / (1000 × 时延 µs)` GB/s，"
        "利用率为有效带宽除以 4000 GB/s。加速比为对应基线的时延中位数除以最终版中位数。"
    )
    table("逻辑形状", "范围 µs", "GB/s", "TB/s", "利用率", "相对 V0", "相对 V1")
    for shape, r in final.items():
        line(
            label(shape),
            f"{r['min_us']:.4f}–{r['max_us']:.4f}",
            f"{r['logical_GB_s']:.2f}",
            f"{r['logical_TB_s']:.4f}",
            f"{r['utilization_pct']:.2f}%",
            f"{r['vs_V0']:.2f}×",
            f"{r['vs_V1']:.2f}×",
        )
    print("\n### 最终版相对 V4 和 V5 的同轮变化\n")
    print(
        "每轮降幅按 `100 × (1 − 最终时延 / 对照版本时延)` 计算，正值代表提速。"
        "每列的两个值依次来自两次实验。两次中位数均至少为 1%，且每次至少 5 轮达标，才标记提速。"
        "退化用对称门槛判定。V4 和 V5 各自与同轮最终版配对，V5 是最终版的直接前身。"
    )
    for baseline in BASELINES:
        print(f"\n#### 以 {baseline} 为对照")
        table("逻辑形状", "降幅中位数 %", "提速 ≥ 1% 轮数", "退化 ≥ 1% 轮数", "结论")
        for shape in SHAPES:
            r = paired[shape, op, baseline]
            line(
                label(shape),
                r["gain_pct"],
                r["wins"],
                r["losses"],
                VERDICT[r["verdict"]],
            )
    print("\n### 最终版流水线计数器\n")
    print(
        "每轮先将各次发射同类管线的忙周期相加，除以该轮 AIV 总周期，再取 14 轮的中位数。"
        "AIV 周期列展示每次调用的计数器合计，不能直接换算为单核时延。"
    )
    table("逻辑形状", "AIV 周期", *PIPE.values())
    for shape, r in final.items():
        line(
            label(shape),
            f"{r['median_aiv_cycles']:,.0f}",
            *(f"{r['median_' + key]:.2%}" for key in PIPE),
        )
    large = final[8192, 8192]
    small = final[32, 4096]
    busiest = max(PIPE, key=lambda p: large["median_" + p])
    print(
        f"\n在 8192 × 8192 上，占比最高的是 {PIPE[busiest]}（{large['median_' + busiest]:.2%}）。"
        f"同一管线在 32 × 4096 上为 {small['median_' + busiest]:.2%}。"
        f"后者的实测中位数为 {small['median_us']:.4f} µs，按 4 TB/s 推算的搬运时间仅 "
        f"{small['min_4TBs_us']:.6f} µs。小输入应同时看绝对时延和利用率。"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    target, cores, data, paired = checked_data(args.path)
    print("# FP4 打包与解包的设备性能\n")
    print(
        f"Ascend 950DT，目标 `{target}`，配置 {cores} 个向量核。"
        f"[逐轮测量]({args.path.name})包含 13 个形状、两个方向、七个版本，共 {len(data) * 14:,} 个轮均值。"
        "每次实验七轮，共两次，逐轮交替版本顺序。所有版本共享预分配的输入，"
        "V0–V5 共享预分配的输出。current 在旧接口下复用输出，新接口直接返回结果。"
        "每轮遍历至少 512 MiB 的输入地址。msprof 记录的 AIV 核函数时长之和除以调用次数得到轮均值，"
        "不含主机调度、核间空隙及分配时间。"
    )
    print(
        "\nV0 是 PyTorch NPU 多算子基线，V1 是初始 TileLang 实现，V2 调整 SIMD 指令，"
        "V3 调整分块和流水，V4 增加小输入调度，V5 是上一版候选，最终版对应公开接口 `current`。"
        "补充的三组形状来自 [DeepSeek 和 NVFP4 示例](cuda.md)。"
    )
    totals(data)
    traffic(data)
    print(
        "\n下文 MTE2 表示从 GM 搬入 UB，MTE3 表示从 UB 写回 GM。Vector 与 Scalar 分别对应向量和标量管线。"
        "这些阶段可以重叠，忙周期比例不能相加，也不能据此推算实际 HBM 字节数。"
    )
    for op in DIRECTIONS:
        direction_tables(data, paired, op)


if __name__ == "__main__":
    main()
