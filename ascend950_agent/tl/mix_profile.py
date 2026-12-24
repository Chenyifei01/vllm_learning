"""Read a single MIX launch with one AIC and two AIVs per block."""

import math
from pathlib import Path
from statistics import fmean

from ..msopprof_reader import _files, _number, _rows, read_profile


_ROLES = {"cube0": "aic", "vector0": "aiv", "vector1": "aiv"}
_SUMMARY = {"total", "avg", "average", "max", "min", "sum", "all"}
_REQUIRED = {"aic": ("cube", "mte2", "fixpipe"), "aiv": ("vec", "mte3")}
_OPTIONAL = {"aic": ("mte1", "mte3", "scalar"), "aiv": ("mte2", "scalar")}
_TRANSFERS = {"aic": ("GM_to_L1", "L0C_to_GM", "L0C_to_L1"), "aiv": ("GM_to_UB", "UB_to_GM")}


def _groups(path, blocks):
    groups = {"aic": [], "aiv": []}
    seen = set()
    for row in _rows(path):
        block = row.get("block_id", "").lower()
        sub = row.get("sub_block_id", "").lower()
        if block in _SUMMARY or sub in _SUMMARY:
            continue
        if not block.isdecimal() or int(block) >= blocks or sub not in _ROLES:
            raise ValueError(f"{path.name} 无法识别 MIX 分块 {block}/{sub}")
        key = (int(block), sub)
        if key in seen:
            raise ValueError(f"{path.name} 存在重复分块 {block}/{sub}")
        seen.add(key)
        groups[_ROLES[sub]].append(row)
    if len(seen) != 3 * blocks:
        raise ValueError(f"{path.name} 未覆盖每个块的 cube0、vector0、vector1")
    return groups


def _values(rows, field, *, optional=False):
    key = field.lower()
    if optional and not any(key in row for row in rows):
        return []
    try:
        return [_number(row[key], key) for row in rows]
    except (KeyError, ValueError) as error:
        raise ValueError(f"{field} 有缺失或非法读数") from error


def _attention_residual(rows, planned_l1_bytes):
    """Record only the paired 128 B residual pattern, without assigning a cause."""
    expected = planned_l1_bytes / len(rows) / 1024
    # Equal query partitions must have the same read count after removing
    # the paired increment. Use unaffected blocks in this very launch.
    base = min(_values(rows, "GM_to_L1_datas(KB)"))
    if not expected <= base <= expected * 1.02:
        return []
    blocks = []
    for row in rows:
        read, write, l1, gm = (_values([row], k + "_datas(KB)")[0] for k in (
            "read_main_memory", "write_main_memory", "GM_to_L1", "L0C_to_GM"))
        if (read != l1 or write != gm or gm not in (0, 0.125)
                or l1 != base + gm):
            return []
        if gm:
            blocks.append(int(row["block_id"]))
    return sorted(blocks)


def _memory(groups, metrics, warnings, planned_l1_bytes, attention):
    for role, paths in _TRANSFERS.items():
        for direction in paths:
            values = _values(groups[role], direction + "_datas(KB)",
                             optional=direction not in {"GM_to_L1", "L0C_to_GM"})
            if values:
                metrics[direction.lower() + "_kb"] = math.fsum(values)
                if direction == "GM_to_L1" and min(values) == 0:
                    raise ValueError("有工作块的 GM 到 L1 读取量为零")
            else:
                warnings.append(f"{direction} 搬运量缺失，保留未知。")
    kb = metrics["gm_to_l1_kb"]
    if not planned_l1_bytes / 2 <= kb * 1024 <= planned_l1_bytes * 2:
        raise ValueError(f"GM 到 L1 计数异常（实测 {kb:g} KB，计划 {planned_l1_bytes / 1024:g} KiB）")
    if metrics["l0c_to_gm_kb"] > 0:
        residual = _attention_residual(groups["aic"], planned_l1_bytes) if attention else []
        if not residual:
            raise ValueError("检测到 L0C 到 GM 写回，与该内核的片上交接设计不符")
        metrics["residual_blocks"] = residual
        warnings.append("部分 AIC 各有 128 B 配对读写，来源未明。保留原始计数，不能据此断言 GM 零写回。")


def _pipelines(groups, metrics, warnings):
    for role, rows in groups.items():
        for pipe in ("",) + _REQUIRED[role] + _OPTIONAL[role]:
            name = role + "_" + pipe if pipe else role
            field = name + "_time(us)"
            try:
                values = _values(rows, field, optional=pipe in _OPTIONAL[role])
            except ValueError as error:
                if pipe not in _OPTIONAL[role]:
                    raise
                warnings.append(str(error))
                continue
            if not values:
                continue
            if pipe not in _OPTIONAL[role] and min(values) <= 0:
                raise ValueError(f"{field} 存在零耗时，需核对流水计数")
            mean = fmean(values)
            metrics[name + "_mean_us"] = mean
            metrics[name + "_max_us"] = max(values)
            if not pipe:
                metrics[name + "_max_over_mean"] = max(values) / mean


def _experiment(metrics):
    # A tail ratio and the total core times are not individual pipe durations.
    times = [k for k in metrics if k.endswith("_mean_us") and k not in ("aic_mean_us", "aiv_mean_us")]
    basis = max(times, key=metrics.get)
    pipe = basis.split("_")[1]
    if pipe in {"cube", "vec"}:
        direction = "tiling"
        change = "保持工作块数和流水级数不变，仅调整矩阵行块大小。"
        expected = "最慢工作块耗时下降，核对 Cube 和 ReLU 两侧的负载变化。"
    elif pipe == "scalar":
        direction = "algorithm"
        change = "仅将一侧可复用的矩阵块移至循环外加载。"
        expected = "标量地址计算和重复搬运减少。"
    else:
        direction = "pipeline"
        change = "固定分块与复用方式，在有多个迭代块时对比串行和双级流水。"
        expected = "计算与搬运的重叠增加，最慢工作块耗时下降。"
    return dict(direction=direction, basis=basis, value=metrics[basis], change=change, expected=expected,
                falsifier="若预期现象未出现或精度合格后独立配对计时无收益，撤销该假设。")


def observe_mix(folder, blocks, planned_l1_bytes, *, attention=False):
    """Gate feedback on complete role coverage and plausible per-launch counters."""
    basic, metrics, warnings = {}, {}, []
    experiment = issue = None
    try:
        folder = Path(folder)
        profile = read_profile(folder)
        basic, warnings = profile["basic"], profile["warnings"]
        if (type(blocks) is not int or blocks <= 0 or basic.get("op_type", "").lower() != "mix"
                or basic.get("block_dim") != str(blocks) or basic.get("mix_block_dim") != str(2 * blocks)):
            raise ValueError("MIX 任务类型或 Block Dim、Mix Block Dim 与计划不符")
        if type(planned_l1_bytes) is not int or planned_l1_bytes <= 0:
            raise ValueError("计划 GM 到 L1 的字节数须为正整数")
        if "task_duration_us" not in basic:
            raise ValueError("缺少有效的 Task Duration(us)")
        metrics["task_duration_us"] = basic["task_duration_us"]
        files = _files(folder)
        groups = {}
        for table in ("Memory", "PipeUtilization", "L2Cache"):
            if table not in files:
                raise ValueError(f"缺少 {table}.csv")
            groups[table] = _groups(files[table], blocks)
        _memory(groups["Memory"], metrics, warnings, planned_l1_bytes, attention)
        _pipelines(groups["PipeUtilization"], metrics, warnings)
        for role, rows in groups["L2Cache"].items():
            for access in ("read", "write"):
                name = f"{role}_{access}_hit_rate"
                try:
                    rates = _values(rows, name + "(%)", optional=True)
                except ValueError as error:
                    warnings.append(str(error))
                    continue
                if rates:
                    metrics[name + "_pct"] = fmean(rates)
        experiment = _experiment(metrics)
    except (ValueError, OSError, OverflowError) as error:
        issue = f"MIX 采集异常，{error}。暂停据此推断瓶颈。"
        warnings.append(issue)
    return dict(diagnostic_only=True, basic=basic, metrics=metrics, experiment=experiment,
                warnings=warnings, issue=issue,
                interpretation="按 AIC、AIV 分别统计有效明细，搬运量按导出的 KB 合计。流水可重叠，"
                               "仅凭这些计数无法证明 L0C→UB 或 UB→L1 直通，也不能用于性能验收。")
