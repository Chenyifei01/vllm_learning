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


def _attention_residual(rows, planned_l1_bytes, increment=0.125):
    """Check one exact paired increment against unaffected, equally loaded peers."""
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
        if (read != l1 or write != gm or gm not in (0, increment)
                or l1 != base + gm):
            return []
        if gm:
            blocks.append(int(row["block_id"]))
    return sorted(blocks)


def _attention_partitions(rows, planned_l1_bytes, query_tiles, metrics):
    """Validate the cyclic assignment by block ID, independently of CSV row order."""
    blocks = len(rows)
    if type(query_tiles) is not int or query_tiles < blocks or planned_l1_bytes % query_tiles:
        raise ValueError("查询块数必须覆盖全部工作块，计划读取字节须能按查询块等分")
    # slot = blocks - 1 - bx, so the last partial wave uses the highest IDs.
    loads = [(query_tiles + block) // blocks for block in range(blocks)]
    metrics["query_tiles_by_block"] = loads
    per_tile = planned_l1_bytes // query_tiles
    by_load = {}
    # Some exports omit both main-memory columns. Whenever present, check
    # every row, including groups with no L0C writes.
    reads = _values(rows, "read_main_memory_datas(KB)", optional=True)
    writes = _values(rows, "write_main_memory_datas(KB)", optional=True)
    l1 = _values(rows, "GM_to_L1_datas(KB)")
    gm = _values(rows, "L0C_to_GM_datas(KB)")
    for i, row in enumerate(rows):
        block = int(row["block_id"])
        count = loads[block]
        if (reads and reads[i] != l1[i]) or (writes and writes[i] != gm[i]):
            raise ValueError(f"AIC 分块 {block} 的主存与搬运读写计数不一致")
        expected = per_tile * count / 1024
        if not expected <= l1[i] - gm[i] <= expected * 1.02:
            raise ValueError(f"AIC 分块 {block} 的 GM 到 L1 计数异常（{count} 个查询块，"
                             f"实测 {l1[i]:g} KB，计划 {expected:g} KiB）")
        by_load.setdefault(count, []).append(row)
    return [(group, per_tile * count * len(group)) for count, group in by_load.items()]


def _memory(groups, metrics, warnings, planned_l1_bytes, attention, query_tiles):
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
    partitions = [(groups["aic"], planned_l1_bytes)]
    if query_tiles is not None:
        partitions = _attention_partitions(groups["aic"], planned_l1_bytes, query_tiles, metrics)
    if metrics["l0c_to_gm_kb"] > 0:
        residual = []
        # The varying outer loop can exhibit a second, distinct 256 B
        # read/write pair. Never mix sizes or apply this to legacy workloads.
        writes = set(_values(groups["aic"], "L0C_to_GM_datas(KB)")) - {0}
        uneven = query_tiles is not None and query_tiles % len(groups["aic"]) != 0
        increment = 0.25 if uneven and writes == {0.25} else 0.125
        for rows, planned in partitions:
            if not any(_values(rows, "L0C_to_GM_datas(KB)")):
                continue
            # Only compare a residual against unaffected peers with the same load.
            paired = _attention_residual(rows, planned, increment) if attention else []
            if not paired:
                raise ValueError("检测到 L0C 到 GM 写回，与该内核的片上交接设计不符")
            residual.extend(paired)
        metrics["residual_blocks"] = sorted(residual)
        size = int(increment * 1024)
        if uneven:
            metrics["residual_bytes_per_block"] = size
        warnings.append(f"部分 AIC 各有 {size} B 配对读写，来源未明。保留原始计数，不能据此断言 GM 零写回。")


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


def observe_mix(folder, blocks, planned_l1_bytes, *, attention=False, query_tiles=None):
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
        if query_tiles is not None and not attention:
            raise ValueError("仅注意力内核支持按查询块校验搬运量")
        if "task_duration_us" not in basic:
            raise ValueError("缺少有效的 Task Duration(us)")
        metrics["task_duration_us"] = basic["task_duration_us"]
        files = _files(folder)
        groups = {}
        for table in ("Memory", "PipeUtilization", "L2Cache"):
            if table not in files:
                raise ValueError(f"缺少 {table}.csv")
            groups[table] = _groups(files[table], blocks)
        _memory(groups["Memory"], metrics, warnings, planned_l1_bytes, attention, query_tiles)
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
