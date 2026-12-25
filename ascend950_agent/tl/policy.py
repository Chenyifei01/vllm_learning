"""Profile-guided queue, exploratory pairs, then fresh randomized confirmation."""
import math
from statistics import median

from ..evaluator import ORDERED_PROTOCOL, context_id, evaluate, median_interval, require
from ..rmsnorm.policy import ordered_baselines, schedule, split
from .attention import MAX_VARIANTS
from .plan import signature, tolerances

REPEATS = 32
WARMUP = 3


def direction(a, b):
    changes = []
    if (a["tile"], a["blocks"], a.get("width")) != (b["tile"], b["blocks"], b.get("width")):
        changes.append("tiling")
        if sum(a.get(k) != b.get(k) for k in ("tile", "blocks", "width")) > 1:
            return "control"
    if a["stages"] != b["stages"]:
        changes.append("pipeline")
    if any(a.get(k) != b.get(k) for k in ("mode", "threads", "normalize", "reuse")):
        changes.append("algorithm")
    for key in ("fused", "reciprocal", "alpha_fused"):
        if a.get(key) != b.get(key):
            changes.append("algorithm")
    return changes[0] if len(changes) == 1 else "control"


def queue(variants, profile):
    # Start with v0, then test the closest one-variable changes first.
    hint = profile.get("experiment") or {}
    preferred = hint.get("direction") if not profile.get("issue") else None
    def score(v):
        d = direction(variants[0], v)
        return (d == "control", d != preferred, v["id"])
    return [0] + [v["id"] for v in sorted(variants[1:], key=score)]


def groups(base, others, count, seed, independent):
    if not others:
        return [[base] for _ in range(count)]
    return schedule(base, others, count, seed, independent, variant_count=MAX_VARIANTS)


def measured(record, base, order):
    require(record["groups"] == order, "配对顺序或候选发生变化")
    require(len(record["rows"]) == sum(map(len, order)), "计时数据不完整")
    require([r[0] for r in record["rows"]] == [i for g in order for i in g], "版本与计划不符")
    times = [us for _, us in record["rows"]]
    alone, pairs = split(base, order, times)
    return alone, pairs, ordered_baselines(base, order, times)


def screen(ids, read, seed):
    require(ids and 0 in ids, "基线未通过精度验证，不能比较收益")
    base, steps = 0, []
    for i in ids[1:]:
        order = groups(base, [i], 8, seed + 100 + i, False)
        _, pairs, _ = measured(read(f"screen-v{i}", order), base, order)
        gain = median(1 - b / a for a, b in pairs[i])
        steps.append(dict(base=base, candidate=i, gain=gain))
        if gain > 0.02 + 1e-12:
            base = i
    return base, steps


def promotion_checks(rounds, base, pairs, alpha, min_gain):
    """Re-test a fine promotion in its new holdout, with the old version as denominator."""
    if min_gain != 0.005:
        return []
    previous = {r["version"] for r in rounds if r["action"] == "VALIDATE_CANDIDATE"}
    checks = []
    for i in sorted(previous - {base}):
        stats = median_interval([1 - new / old for new, old in pairs[i]], alpha)
        ci = stats["interval"]
        passed = bool(ci and ci[0] > min_gain and not math.isclose(ci[0], min_gain, abs_tol=1e-12))
        checks.append(dict(previous=i, reduction=stats["median"], interval=ci, passed=passed))
    return checks


def confirmation(design, settings, meta, checks, read):
    # Keep the pilot and screen at 2%. Only fresh holdout data can promote
    # a sub-2% challenger in a fine search.
    min_gain = settings.get("min_gain", 0.02)
    require(min_gain in (0.005, 0.02), "确认换版门槛只支持 0.5% 或 2%")
    ids = [i for i in settings["order"] if checks[str(i)]["status"] == "pass"]
    seed, batches, limit = settings["seed"], settings["batches"], settings["rounds"]
    base, steps = screen(ids, read, seed)
    variants = design["variants"]
    atol, rtol = tolerances(design)
    build = {i: checks[str(i)]["build"] for i in ids}
    rounds = []
    alpha = 0.05 / (limit * (1 + 3 * (len(ids) - 1)))
    for j in range(limit):
        others = [i for i in ids if i != base]
        order = groups(base, others, batches, seed + 1000 + j, True)
        label = f"confirm-{j}"
        v = variants[base]
        ctx = dict(design["query"])
        ctx.update(meta, mode=v["mode"], blocks=v["blocks"], build=build[base], golden=design["golden"],
                   scenario=design["scenario"], inputs=checks[str(base)]["checks"][0]["dataset"]["inputs"],
                   device=settings["device"], frequency=settings["frequency"], cache="warm", seed=seed,
                   scope="torch_npu_graph_event", repeats=REPEATS, warmup=WARMUP, round=j,
                   baseline_protocol=ORDERED_PROTOCOL, order_sha256=signature(order), atol=atol, rtol=rtol)
        if "min_gain" in settings:
            ctx["min_gain"] = min_gain
        tensors = [dict(t) for t in design["tensors"]]
        if design["kind"] == "rmsnorm":
            tensors[1]["passes"] = v["blocks"]
        if design["kind"] == "attention":
            tensors[1]["passes"] = tensors[2]["passes"] = design["m"] // v["tile"]
        if design["kind"] == "matmul_relu":
            tiles = (design["m"] // v["tile"]) * (design["n"] // v["width"])
            for t, side, count in zip(tensors, ("left", "right"),
                                      (design["m"] // v["tile"], design["n"] // v["width"])):
                t["passes"] = (v["blocks"] if v["reuse"] == side else tiles) // count
        frozen = dict(id=f"tilelang-{design['scenario'][:12]}-v{base}-r{j}", origin="board",
                      context=ctx, tensors=tensors)
        key = context_id(frozen)
        record = read(label, order, frozen)
        alone, pairs, ordered = measured(record, base, order)
        path = label + ".json"
        trials = [dict(base=build[base], build=build[i], correct=True, context_id=key,
                       direction=direction(v, variants[i]), pairs_us=pairs[i], record=path) for i in others]
        pending = ["存在未通过编译或精度的候选，检查诊断记录"] if len(ids) != len(variants) else []
        promotions = promotion_checks(rounds, base, pairs, alpha, min_gain)
        failed = [p["previous"] for p in promotions if not p["passed"]]
        pending.extend(f"v{base} 相对 v{i} 的独立降幅下界未超过 {min_gain:.1%}" for i in failed)
        case = dict(frozen, verification=dict(context_id=key, passed=True, record="checks.json"),
                    timing=dict(context_id=key, samples_us=alone, ordered_baselines_us=ordered,
                                holdout=True, independent=True, record=path),
                    search=dict(paired_holdout=True, trials=trials, pending=pending))
        result = evaluate(case, min_gain=min_gain, alpha=alpha)
        action = result["search_action"]
        rounds.append(dict(version=base, batches=batches, action=action, median_us=result["timing_us"]["median"]))
        if j + 1 == limit:
            break
        if action == "VALIDATE_CANDIDATE":
            index = max((i for i, t in enumerate(result["trials"]) if t["decision"] == "BETTER"),
                        key=lambda i: result["trials"][i]["gain"]["median"])
            base = others[index]
        elif (action == "REMEASURE" or (action == "CONTINUE" and failed)) and batches < 128:
            batches = min(128, batches * 2)
        else:
            break
    return dict(screen=steps, rounds=rounds, version=base, case=case, judge=result,
                interval_alpha=alpha, valid=ids, complete=action in ("STOP_SEARCH", "STOP_NEAR_BOUND"))
