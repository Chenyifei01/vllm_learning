"""Describe single msOpProf launches, separately from holdout timing."""

import math
from pathlib import Path

from ..msopprof_reader import _files, _rows, read_profile


_TABLES = {"Memory": "memory", "PipeUtilization": "pipe", "L2Cache": "l2"}
_TOTALS = {"read_main_memory_kb", "write_main_memory_kb", "gm_to_ub_kb",
           "ub_to_gm_kb", "gm_to_l1_kb", "l0c_to_gm_kb"}
_PROBES = {
    "tail": ("tiling", "固定工作块数，只改变尾块分配，使各块工作量更均匀。",
             "最慢块用时和最大值与均值之比下降。"),
    "scalar": ("algorithm", "只将一处循环不变的地址计算移到循环外。", "标量流水平均耗时下降。"),
    "vec": ("algorithm", "在精度契约允许时，只拆分一条长向量累加依赖链。", "向量平均耗时下降。"),
    "cube": ("tiling", "固定 K 方向切分，只调整矩阵行块大小以减少边界补齐。", "最慢计算块用时下降。"),
    "mte1": ("pipeline", "只提前下一块从 L1 进入计算缓冲区的时机。", "计算与搬运重叠增加。"),
    "mte2": ("pipeline", "若片上空间允许，只将输入缓冲由一份改成两份。",
             "输入搬运与计算重叠增加，读取总量基本不变。"),
    "mte3": ("pipeline", "若片上空间允许，只将输出缓冲由一份改成两份。",
             "写回与计算重叠增加，写回总量基本不变。"),
    "fixpipe": ("pipeline", "只提前已完成的矩阵分块的写回时机。", "尾部写回等待缩短。"),
}


def _experiment(metrics):
    # max/mean above 1.3 is a triage heuristic, not a saturation criterion.
    tails = [k for k in metrics if k.endswith("_max_over_mean") and metrics[k] > 1.3]
    times = [k for k in metrics if k.endswith("_mean_us") and k.split("_")[1] in _PROBES and metrics[k] > 0]
    if not tails and not times:
        return dict(direction="unknown", change="补采覆盖全部工作块的绝对流水耗时。",
                    expected="能逐项核对工作块和流水耗时。", falsifier="覆盖仍不完整则保留未知。")
    basis = max(tails or times, key=metrics.get)
    direction, change, expected = _PROBES["tail" if tails else basis.split("_")[1]]
    return dict(direction=direction, basis=basis, value=metrics[basis], change=change, expected=expected,
                falsifier="若预期现象未出现，或精度合格后独立配对计时仍无可信收益，撤销该假设。")


def _complete(path, blocks):
    # Counts alone can hide one missing block plus two sub-blocks of another.
    ids = [int(row["block_id"]) for row in _rows(path) if row.get("block_id", "").isdecimal()
           and row.get("sub_block_id", "").lower() not in {"total", "avg", "average", "max", "min", "sum", "all"}]
    return len(ids) == blocks and sorted(ids) == list(range(len(ids)))


def observe(directory: Path) -> dict:
    """Only aggregate a field when all logical blocks have valid observations."""
    directory = Path(directory)
    profile = read_profile(directory)
    basic, warnings = profile["basic"], profile["warnings"]
    metrics = {k: basic[k] for k in ("task_duration_us",) if k in basic}
    raw = basic.get("block_dim", "")
    blocks = int(raw) if raw.isdecimal() else 0
    if not blocks or basic.get("mix_block_dim", "0") != "0" or "mix" in basic.get("op_type", "").lower():
        warnings.append("缺少可核对的 Block Dim 或存在混合分块，暂不合计明细。")
        blocks = 0
    files = _files(directory)
    for table, category in _TABLES.items():
        if not blocks or table not in files:
            continue
        if not _complete(files[table], blocks):
            warnings.append(f"{table} 工作块覆盖不完整或含多行子块，不汇总该表。")
            continue
        for field, stats in profile[category].items():
            if stats["count"] != blocks:
                warnings.append(f"{field} 有效明细仅 {stats['count']}/{blocks}，已排除。")
                continue
            mean = stats["mean"]
            if category == "memory":
                total = mean * blocks
                if math.isfinite(total):
                    metrics[field.lower().removesuffix("_datas(kb)") + "_kb"] = total
            elif category == "l2":
                metrics[field.replace("(%)", "_pct")] = mean
            elif field.endswith("_ratio"):
                metrics[field] = mean
            else:
                pipe = field.removesuffix("_time(us)")
                metrics[pipe + "_mean_us"] = mean
                metrics[pipe + "_max_us"] = stats["max"]
                if pipe in ("aiv", "aic") and mean > 0 and blocks > 1:
                    metrics[pipe + "_max_over_mean"] = stats["max"] / mean
    if not any(k in metrics for k in _TOTALS):
        warnings.append("没有覆盖全部工作块的搬运量，不能据此推断流量。")
    return dict(diagnostic_only=True, basic=basic, warnings=warnings, metrics=metrics,
                experiment=_experiment(metrics),
                interpretation="流水耗时、占比和命中率按明细等权平均。搬运量保留导出 KB。流水可重叠。"
                               "最大值与均值之比超过 1.3 仅提示检查尾块。单次采集不能用于性能验收。")


def compare_profiles(left: Path, right: Path) -> dict:
    """Report observed right-minus-left changes, never a speedup or stop verdict."""
    a, b = observe(left), observe(right)
    warnings = ["差值按右侧减左侧。占比差按小数，命中率差按百分点。须另核对输入、设备、构建与缓存条件。",
                "单次 Task Duration 和计数器仅供诊断，收益与收敛需独立配对验证。"]
    x, y = a["basic"], b["basic"]
    conflicts = [k for k in ("soc", "device_id", "op_type", "op_name", "current_freq", "rated_freq")
                 if k in x and k in y and x[k] != y[k]]
    keys = a["metrics"].keys() & b["metrics"].keys()
    if conflicts:
        warnings.append(f"两次采集的 {', '.join(conflicts)} 不一致，仅并列展示。")
        keys.clear()
    elif x.get("block_dim") != y.get("block_dim"):
        warnings.append("工作块数量不同，不对比逐块统计。")
        keys &= _TOTALS | {"task_duration_us"}
    delta = {k: b["metrics"][k] - a["metrics"][k] for k in sorted(keys)}
    observations = []
    for k, label in (("read_main_memory_kb", "主存读取"), ("write_main_memory_kb", "主存写入")):
        if k in delta:
            observations.append(f"{label}计数差为 {delta[k]:+,.3f} KB。")
    times = [k for k in delta if k.endswith("_mean_us") and k.split("_")[1] in _PROBES]
    if times:
        k = max(times, key=lambda item: abs(delta[item]))
        pipe = k.removesuffix("_mean_us")
        note = f"平均耗时变化最大的是 {pipe.upper()}，差值 {delta[k]:+.3f} μs"
        if pipe + "_ratio" in delta:
            note += f"，同期占比差 {100 * delta[pipe + '_ratio']:+.2f} 个百分点"
        observations.append(note + "。需结合绝对工作量排查，不能由占比推断饱和。")
    experiment = b["experiment"]
    field = "read_main_memory_kb"
    if field in delta and abs(delta[field]) > 0.1 * max(a["metrics"][field], b["metrics"][field]):
        experiment = dict(direction="algorithm", basis=field, value=delta[field],
                          change="固定分块、地址与预热方式，只切换两种输入加载策略，核对逻辑读取量。",
                          expected="主存读取计数的差异可复现，并能由读取范围或缓存命中变化解释。",
                          falsifier="若读量差异消失或精度通过后独立计时无收益，撤销读量主导耗时的假设。")
    return dict(diagnostic_only=True, left=a, right=b, delta=delta, warnings=warnings,
                observations=observations, experiment=experiment)
