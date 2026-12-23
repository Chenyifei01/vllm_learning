"""Read one msOpProf kernel launch for diagnosis only (CANN 9.2 field names)."""

import csv
import math
import re
from pathlib import Path
from statistics import fmean


def transfer_warning(observed_kb, planned_bytes):
    """Sanity check only for our known dense GM-to-UB access patterns."""
    if observed_kb is None or observed_kb * 1024 < planned_bytes / 2:
        measured = "缺失" if observed_kb is None else f"{observed_kb:g} KB"
        return (f"GM 到 UB 计数异常（实测 {measured}，计划 {planned_bytes / 1024:g} KiB）。"
                "需重新采集，勿据此推断瓶颈。")
    return None


_TABLES = ("OpBasicInfo", "PipeUtilization", "L2Cache", "Memory")
_MISSING = {"", "-", "na", "n/a", "nan", "null"}
_PIPES = {"aiv": ("vec", "mte2", "mte3", "scalar"),
          "aic": ("cube", "mte1", "mte2", "mte3", "fixpipe", "scalar")}
_FIELDS = {
    "PipeUtilization": ["aic_time(us)", "aiv_time(us)"] + [
        f"{core}_{pipe}_{suffix}" for core, pipes in _PIPES.items()
        for pipe in pipes for suffix in ("time(us)", "ratio")
    ],
    "L2Cache": [f"{core}_{rw}_hit_rate(%)" for core in _PIPES for rw in ("read", "write")],
    "Memory": ["read_main_memory_datas(KB)", "write_main_memory_datas(KB)",
               "GM_to_UB_datas(KB)", "UB_to_GM_datas(KB)", "GM_to_L1_datas(KB)",
               "L0C_to_GM_datas(KB)"],
}


def _files(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise ValueError(f"找不到上板采集目录 {directory}")
    files = {}
    stamps = set()
    for path in directory.iterdir():
        if not path.is_file() or path.suffix.lower() != ".csv":
            continue
        for name in _TABLES:
            match = re.fullmatch(name + r"(?:_(\d+))?", path.stem, re.I)
            if match:
                stamps.add(match[1])
                if name in files or len(stamps) > 1:
                    raise ValueError("存在多份同类 CSV 或时间戳不一致，请选择单次单 kernel 目录")
                files[name] = path
    return files


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            header = [key.strip().lower().replace(" ", "_").replace("μs", "us").replace("µs", "us")
                      for key in next(reader, [])]
            names = [key for key in header if key]
            if len(names) != len(set(names)):
                raise ValueError(f"{path.name} 存在重名列")
            rows = []
            for row in reader:
                if not any(value.strip() for value in row):
                    continue
                if any(value.strip() for value in row[len(header):]):
                    raise ValueError(f"{path.name} 第 {reader.line_num} 行列数异常")
                rows.append({key: value.strip() for key, value in zip(header, row)
                             if key and value.strip().lower() not in _MISSING})
            return rows
        except csv.Error as error:
            raise ValueError(f"{path.name} CSV 解析失败") from error


def _number(raw: str, key: str) -> float:
    if key.endswith("_ratio"):
        value = float(raw.removesuffix("%")) / (100 if raw.endswith("%") else 1)
        limit = 1
    elif key.endswith("(%)"):
        value, limit = float(raw.removesuffix("%")), 100
    else:
        value, limit = float(raw), math.inf
    if not math.isfinite(value) or not 0 <= value <= limit:
        raise ValueError
    return value


def _summarize(name: str, rows: list[dict], warnings: list[str]) -> dict:
    # Logical block/sub-block rows can outnumber physical cores. Never average
    # the export's summary rows or count missing measurements as zero.
    seen = set()
    samples = {key: [] for key in _FIELDS[name]}
    invalid = set()
    for row in rows:
        block = row.get("block_id", "")
        sub = row.get("sub_block_id", "").lower()
        if not block.isdecimal() or sub in {"total", "avg", "average", "max", "min", "sum", "all"}:
            continue
        identity = (int(block), sub)
        if identity in seen:
            raise ValueError(f"{name} 存在重复的 block 和 sub-block {identity}，请排除多次采集")
        seen.add(identity)
        for key, values in samples.items():
            value = row.get(key.lower())
            if value is not None:
                try:
                    values.append(_number(value, key))
                except ValueError:
                    invalid.add(key)
    if invalid:
        warnings.append(f"{name} 忽略非法读数，涉及 {', '.join(sorted(invalid))}")
    result = {key: {"count": len(v), "min": min(v), "mean": fmean(v), "max": max(v)}
              for key, v in samples.items() if v}
    if not result:
        warnings.append(f"{name} 缺少可解析的明细数据，请核对 block_id 和采集项")
    return result


def _observations(pipe: dict, l2: dict, memory: dict) -> list[str]:
    notes = []
    for core, names in _PIPES.items():
        times = pipe.get(f"{core}_time(us)")
        if times and times["count"] > 1:
            notes.append(f"{core.upper()} 执行时间范围 {times['min']:.3f} 至 {times['max']:.3f} μs。"
                         "结合分块和尾块检查能否缩短最长路径。")
        roles = [f"{p.upper()} {pipe[key]['mean']:.1%}" for p in names
                 if (key := f"{core}_{p}_ratio") in pipe]
        if roles:
            notes.append(f"{core.upper()} 各流水周期占比按有效明细行等权平均，{'、'.join(roles)}。"
                         "流水可重叠，占比不能相加或直接判定饱和。")
        read = l2.get(f"{core}_read_hit_rate(%)")
        if read:
            notes.append(f"{core.upper()} 的 L2 读命中率行均值为 {read['mean']:.2f}%，"
                         "核对缓存预热条件，按请求量加权后才能估计整体命中率。")
    if memory:
        notes.append("请分别核对主存和片上搬运量，GM 与 UB 之间的流量可能经过缓存。")
    return notes


def read_profile(directory: Path) -> dict:
    """Read direct children only. Do not derive device type from Device ID."""
    files = _files(directory)
    warnings = [f"缺少 {name}.csv" for name in _TABLES if name not in files]
    tables = {name: _rows(path) for name, path in files.items()}
    rows = tables.get("OpBasicInfo", [])
    if len(rows) > 1:
        raise ValueError("OpBasicInfo 存在多个任务，请选择单次单 kernel 采集")
    row = rows[0] if rows else {}
    basic = {key: row[key] for key in ("op_name", "op_type", "block_dim", "mix_block_dim",
                                      "device_id", "current_freq", "rated_freq") if key in row}
    for key in ("soc", "soc_version", "soc_name", "chip_type", "device_model", "device_type"):
        if key in row:
            basic["soc"] = row[key]
            break
    if "soc" not in basic:
        warnings.append("采集缺少 SoC 型号，需另行核对硬件，Device ID 仅标识设备编号")
    try:
        duration = _number(row["task_duration(us)"], "task_duration(us)")
        if duration == 0:
            raise ValueError
        basic["task_duration_us"] = duration
    except (KeyError, ValueError):
        warnings.append("缺少有效 Task Duration(us)，不使用各核时间替代")
    if basic.get("current_freq") and basic.get("rated_freq") and basic["current_freq"] != basic["rated_freq"]:
        warnings.append("采集频率和额定频率读数不同，请核对频率状态后复测")
    stats = {name: _summarize(name, tables[name], warnings) if name in tables else {}
             for name in _FIELDS}
    pipe, l2, memory = stats["PipeUtilization"], stats["L2Cache"], stats["Memory"]
    return {"basic": basic, "pipe": pipe, "l2": l2, "memory": memory,
            "warnings": warnings, "observations": _observations(pipe, l2, memory)}
