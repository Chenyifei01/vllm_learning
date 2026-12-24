"""A bounded search on one frozen RMSNorm contract. No board access here."""

import math
import random
import warnings
from statistics import median
from typing import NamedTuple

from ..evaluator import ORDERED_PROTOCOL, context_id, positive, require
from ..judge import run
from ..msopprof_reader import transfer_warning
from .golden import COLS, contract


class Config(NamedTuple):
    reuse: bool
    buffers: int
    chains: int
    rows_per_tile: int


# The launch IDs are also checked by the native tests against kernel.h.
VARIANTS = (
    Config(False, 1, 1, 1), Config(True, 1, 1, 1), Config(True, 2, 1, 1),
    Config(True, 2, 4, 1), Config(True, 2, 4, 2), Config(True, 1, 4, 1),
    Config(True, 1, 4, 2), Config(True, 2, 1, 2), Config(True, 1, 1, 2),
)
DIRECTIONS = {"buffers": "pipeline", "chains": "algorithm", "rows_per_tile": "tiling",
              "reuse": "tiling"}
MIN_GAIN = 0.02
REPEATS = 32
WARMUP = 4


def plan(rows, aiv):
    spec = contract(rows)
    require(type(aiv) is int and 1 <= aiv <= 1024, "可用 AIV 数无效")
    blocks = min(aiv, rows)
    candidates = []
    for i, v in enumerate(VARIANTS):
        reads = rows + (blocks if v.reuse else rows)
        candidates.append(dict(variant=i, **v._asdict(), gm_to_ub_bytes=reads * COLS * 4,
                               ub_to_gm_bytes=spec["write_bytes"],
                               queue_bytes=(1 + 2 * v.buffers * v.rows_per_tile) * COLS * 4))
    return dict(contract=spec, blocks=blocks, max_rows_per_block=(rows + blocks - 1) // blocks,
                candidates=candidates, min_gain=MIN_GAIN, repeats=REPEATS, warmup=WARMUP)


def neighbors(v):
    """Single-variable contrasts. Keep the reload control separate from the grid."""
    result = {}
    for i, candidate in enumerate(VARIANTS):
        diff = [k for k in Config._fields if getattr(candidate, k) != getattr(VARIANTS[v], k)]
        if len(diff) == 1:
            result[i] = diff[0]
    return result


def rivals_for(v, scope="all"):
    """New collections confirm the entire grid. Older runs used a local subset."""
    require(scope in ("all", "neighbors") and v in range(len(VARIANTS)), "未知确认范围或版本")
    if scope == "all":
        return [i for i in range(len(VARIANTS)) if i != v]
    return sorted(neighbors(v).keys() | ({0} if v else set()))


def signals(p, blocks):
    basic = p["basic"]
    require(basic.get("op_name", "").split("(")[0] in {"rms_norm", "_Z8rms_normPhS_S_jj"} and
            int(basic.get("block_dim", 0)) == blocks, "采集与 RMSNorm 启动不匹配")

    def read(table, key, total=False):
        item = p[table].get(key, {})
        require(item.get("count") == blocks, f"{key} 缺少完整分块明细")
        return item["mean"] * (blocks if total else 1)

    return dict(gm_to_ub_kb=read("memory", "GM_to_UB_datas(KB)", True),
                ub_to_gm_kb=(read("memory", "UB_to_GM_datas(KB)", True)
                             if "UB_to_GM_datas(KB)" in p["memory"] else None),
                **{k: read("pipe", f"aiv_{k}_time(us)") for k in ("vec", "scalar", "mte2", "mte3")})


def priority(v, counters, experiment):
    """Queue the most plausible untested neighbor. Pipe times may overlap."""
    options = neighbors(v)
    if counters.get("warning"):
        return sorted(options)
    c = counters
    expected = experiment["candidates"][1]["gm_to_ub_bytes"] / 1024
    scores = {"buffers": max(c["mte2"], c["mte3"]), "chains": c["vec"],
              "rows_per_tile": c["scalar"], "reuse": c["mte2"] if c["gm_to_ub_kb"] > expected else 0}
    return sorted(options, key=lambda other: (-scores[options[other]], other))


def schedule(v, rivals, batches, seed, independent, *, variant_count=len(VARIANTS)):
    """Randomize pairs without mixing ranking samples and final confirmation."""
    require(1 <= batches <= 128 and rivals and v not in rivals and
            len(set(rivals)) == len(rivals), "配对计划无效")
    rng = random.Random(seed)
    groups = []
    for other in rivals:
        require(v in range(variant_count) and other in range(variant_count), "未知候选")
        flip = rng.randrange(2)
        for i in range(batches):
            groups.append([v, other] if (i + flip) % 2 else [other, v])
    if independent:
        groups.extend([[v] for _ in range(batches)])
    rng.shuffle(groups)
    return groups


def _measurements(v, groups, samples):
    require(sum(map(len, groups)) == len(samples) and all(positive(t) for t in samples),
            "计时与随机化计划不一致")
    values = iter(samples)
    for group in groups:
        require(group == [v] or (len(group) == 2 and v in group and group[0] != group[1]), "配对缺少对照")
        yield {index: next(values) for index in group}


def ordered_baselines(v, groups, samples):
    """One incumbent entry per group in run order, including both AB and BA."""
    return [times[v] for times in _measurements(v, groups, samples)]


def split(v, groups, samples):
    alone, pairs = [], {}
    for times in _measurements(v, groups, samples):
        if len(times) == 1:
            alone.append(times[v])
            continue
        other = next(index for index in times if index != v)
        pairs.setdefault(other, []).append([times[v], times[other]])
    return alone, pairs


def search(profile, measure, experiment, *, legacy_order=False):
    """Explore all nine candidates, profiling each new incumbent once.

    v1 anchors the reuse grid. Ranking only proposes a winner. All confirmation
    measurements below are collected after both the winner and rivals freeze.
    """
    profiled, history, visited = {}, [], {0}

    def inspect(v):
        if v not in profiled:
            data = signals(profile(v), experiment["blocks"])
            issue = transfer_warning(data["gm_to_ub_kb"], experiment["candidates"][v]["gm_to_ub_bytes"])
            if issue:
                warnings.warn(f"v{v} {issue}", RuntimeWarning)
                if not legacy_order:
                    data["warning"] = issue
            profiled[v] = data
        return profiled[v]

    anchor = winner = 0
    while len(visited) < len(VARIANTS):
        # Revisit the most recent frontier with an unexplored neighbor.
        for base in dict.fromkeys([anchor, *reversed([h["candidate"] for h in history]), 0]):
            if neighbors(base).keys() - visited:
                break
        order = priority(base, inspect(base), experiment)
        other = next(i for i in order if i not in visited)
        # Use the reigning winner as the timing control even at a different frontier.
        groups = schedule(winner, [other], 8, 700 + len(visited), False)
        times = measure(groups, f"screen-{other}")
        _, pairs = split(winner, groups, times)
        gain = median(1 - b / a for a, b in pairs[other])
        history.append(dict(frontier=base, priority=order, change=neighbors(base)[other],
                            control=winner, candidate=other, gain=gain))
        visited.add(other)
        if gain > MIN_GAIN and not math.isclose(gain, MIN_GAIN, abs_tol=1e-12):
            winner = other
        anchor = winner if winner else 1
    inspect(winner)
    return dict(winner=winner, steps=history, signals=profiled)


def freeze(v, rows, meta, build, inputs, oracle, *, scope="all"):
    spec = contract(rows)
    blocks = min(meta["aiv"], rows)
    ctx = {k: spec[k] for k in ("operator", "shape", "layout", "dtype", "epsilon", "contiguous")}
    ctx.update(meta, mode="SIMD", cache="warm", slots=1, blocks=blocks, repeats=REPEATS,
               baseline_protocol=ORDERED_PROTOCOL, confirmation_scope=scope,
               scope="acl_event_batch", golden=oracle, inputs=inputs, build=f"{build}/v{v}")
    spec["tensors"][1]["passes"] = blocks if VARIANTS[v].reuse else rows
    return dict(id=f"rmsnorm-{rows}x{COLS}-v{v}", origin="board", context=ctx, tensors=spec["tensors"])


def decide(frozen, v, groups, times, verified, record):
    """Only direct neighbors count toward the three-direction local stop."""
    key = context_id(frozen)
    ctx = frozen["context"]
    require(ctx["build"].endswith(f"/v{v}"), "确认版本发生变化")
    alone, pairs = split(v, groups, times)
    near = neighbors(v)
    scope = ctx["confirmation_scope"] if "baseline_protocol" in ctx else "neighbors"
    require(sorted(pairs) == rivals_for(v, scope), "实际对照集合与冻结范围不符")
    require(len(alone) >= 20 and all(len(p) == len(alone) for p in pairs.values()), "留出批次不足或不配平")
    require(all(verified.get(i) is True for i in {v, *pairs}), "精度或边界检查未通过")
    trials = [dict(context_id=key, direction=DIRECTIONS.get(near.get(i), "control"), base=ctx["build"],
                   build=ctx["build"].rsplit("/", 1)[0] + f"/v{i}", correct=True,
                   record=record, pairs_us=pairs[i]) for i in sorted(pairs)]
    case = dict(frozen, verification=dict(context_id=key, passed=True, record="verification.json"),
                timing=dict(context_id=key, independent=True, holdout=True, record=record, samples_us=alone,
                            ordered_baselines_us=ordered_baselines(v, groups, times)),
                search=dict(paired_holdout=True, trials=trials,
                            pending=[] if v else ["补齐起始版本的单变量对照"] if scope == "all"
                            else ["权重复用网格的组合收益"]))
    report = run([case], [])
    return case, report, pairs.get(0, [])
