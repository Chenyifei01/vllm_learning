"""Conditional overlap bounds for one replay-verified MIX PipeUtilization table.

Each listed duration must model time active in the same sub-block window.
Only the marginal durations are observed. There is no shared time axis across
sub-blocks and neither synchronisation waits nor critical paths are measured.
"""

from fractions import Fraction
from pathlib import Path

from ..evaluator import require
from ..msopprof_reader import _files, _number
from .mix_profile import _groups, _OPTIONAL, _REQUIRED


def _duration(row, key, limit=None, optional=False):
    if optional and key not in row:
        return None
    try:
        # Keep the exported decimal precision when subtracting nearby times.
        value = Fraction(str(_number(row[key], key)))
    except (KeyError, ValueError) as error:
        raise ValueError(f"{key} 缺失或非法") from error
    require(optional or value > 0, f"{key} 必须大于零")
    require(limit is None or value <= limit, f"{key} 超出子块时间窗口")
    return value


def _bounds(window, durations):
    """Bounds on wall time with at least two active pipes, none, and both of a pair."""
    a, b = durations[:2]
    ordered = sorted(durations, reverse=True)
    largest = ordered[0]
    total = sum(ordered)
    # For any k pipes, at most one is active outside their overlap. If the
    # overlap lasts x, the sum is at most window + (k - 1) * x. The k
    # largest durations give the strongest inequality at each k.
    lower = max((sum(ordered[:k]) - window) / (k - 1) for k in range(2, len(ordered) + 1))
    overlap = max(0, lower), min(window, total / 2, total - largest)
    uncovered = max(0, window - total), window - largest
    pair = max(0, a + b - window), min(a, b)
    return overlap, uncovered, pair


def _role(role, rows):
    rows.sort(key=lambda r: (int(r["block_id"]), r["sub_block_id"].lower()))
    times = [_duration(r, f"{role}_time(us)") for r in rows]
    columns = {}
    omitted = []
    for name in _REQUIRED[role] + _OPTIONAL[role]:
        values = [_duration(row, f"{role}_{name}_time(us)", t, name in _OPTIONAL[role])
                  for row, t in zip(rows, times)]
        if None in values:
            omitted.append(name)
        else:
            columns[name] = values

    # Average bounds, not durations. The clipping and sorting are nonlinear.
    bounds = [_bounds(t, values) for t, values in zip(times, zip(*columns.values()))]
    count = len(rows)
    overlap, uncovered, pair = [
        [float(sum(side) / count) for side in zip(*intervals)] for intervals in zip(*bounds)
    ]
    peak = max(times)
    slow = rows[times.index(peak)]
    mean = sum(times) / count
    return dict(rows=count, pipes=list(columns), omitted_pipes=omitted,
                mean_us=float(mean), max_us=float(peak), tail_ratio=float(peak / mean),
                slowest=f"{int(slow['block_id'])}/{slow['sub_block_id'].lower()}",
                overlap_us=overlap, uncovered_us=uncovered,
                pair=list(columns)[:2], pair_us=pair,
                interpretation="假设所列流水计数均为同一子块窗口内的活跃时长。"
                               "区间按子块分别计算上下界后等权平均。未覆盖时长不能归因为同步等待。")


def analyze(folder, blocks):
    """Summarize one verified launch by role, excluding all summary rows."""
    require(type(blocks) is int and blocks > 0, "需要正整数逻辑块数")
    files = _files(Path(folder))
    require("PipeUtilization" in files, "缺少 PipeUtilization.csv")
    groups = _groups(files["PipeUtilization"], blocks)
    return {role: _role(role, rows) for role, rows in groups.items()}
