"""Reassess verified TileLang runs without editing the original search evidence."""

from ..evaluator import context_id, evaluate, positive, require, valid_text
from .plan import signature


_SCHEMA = "tl-limits-v1"
_BINDINGS = {"context_id", "soc", "scope", "cache"}
_COMMON = _BINDINGS | {"kind", "resource", "unit", "work", "per_us", "source"}
_EXTRA = {"bound": {"basis", "necessity", "capacity", "reviewer"},
          "reference": {"protocol", "interval_us"}, "plan": set()}


def require_new_measurements(case, seen):
    """Compare actual holdout values independently of evidence bindings and seeds."""
    timing = case["timing"]
    samples = timing.get("samples_us", ()) if isinstance(timing, dict) else timing
    trials = case.get("search", {}).get("trials", [])
    # Keep order within each series and retain multiplicities. The interleaved
    # baseline trace reuses these samples and can change with the seed's schedule.
    series = sorted(tuple(map(tuple, t.get("pairs_us", ()))) for t in trials)
    key = (tuple(samples), tuple(series))
    require(key not in seen, "同一份计时不能重复计入")
    seen.add(key)


def template(results):
    """Expose the scope of each replay, without exporting paths or runtime versions."""
    runs, seen = [], set()
    for result in results:
        case = result["case"]
        require(case["origin"] == "board" and not case.get("resources") and not case.get("vf"),
                "需要未附加资源模型的 TileLang 实板回放")
        require_new_measurements(case, seen)
        ctx = case["context"]
        # Bind exact timings as well as the scene. A repeat can reuse the same seed.
        run = dict(context_id=context_id(case), timing_sha256=signature([case["timing"], case["search"]]),
                   soc=ctx["soc"], scope=ctx["scope"], cache=ctx["cache"], seed=ctx["seed"],
                   operator=ctx["operator"], shape=ctx["shape"], dtype=ctx["dtype"], layout=ctx["layout"],
                   resources=[])
        protocol = {k: ctx[k] for k in ("mode", "aic", "aiv", "blocks", "repeats", "warmup") if k in ctx}
        protocol.update(device_sha256=signature(ctx["device"]), frequency_sha256=signature(ctx["frequency"]),
                        tensors_sha256=signature(case["tensors"]))
        runs.append(dict(run, protocol=protocol))
    require(runs and len({r["timing_sha256"] for r in runs}) == len(runs), "需要独立且不重复的回放")
    return dict(schema=_SCHEMA, runs=runs)


def _resources(run, terms):
    require(isinstance(terms, list), "resources 必须为列表")
    reference = False
    for term in terms:
        require(isinstance(term, dict), "资源条款须为对象")
        kind = term.get("kind")
        require(isinstance(kind, str) and kind in _EXTRA and set(term) == _COMMON | _EXTRA[kind],
                "资源类型或字段不符，请核对 bound、reference 和 plan 所需证据")
        require(all(term[k] == run[k] for k in _BINDINGS), "资源与所属回放场景不一致")
        if kind == "reference":
            require(not reference, "同一轮只能指定一份独立参照")
            reference = True
            require(signature(term["protocol"]) == signature(run["protocol"]), "经验参照与目标计时协议不符")
            interval = term["interval_us"]
            require(isinstance(interval, list) and len(interval) == 2
                    and all(type(t) in (int, float) for t in interval) and 0 < interval[0] <= interval[1],
                    "经验参照需要按下限、上限排列的微秒区间")
        elif kind == "bound":
            reviewer = term["reviewer"]
            require(valid_text(reviewer) and reviewer.strip().lower() not in {"demo", "simulated", "todo"},
                    "物理约束需要真实复核人")
    # evaluate/resource_times checks the numeric units, interval, source, physical
    # rationale and work references. Never auto-fill a missing context binding.
    return terms


def _bind(expected, evidence):
    require(isinstance(evidence, dict) and set(evidence) == {"schema", "runs"}
            and evidence["schema"] == _SCHEMA and isinstance(evidence["runs"], list),
            "资源证据的版本或字段不符")
    pending = {r["timing_sha256"]: r for r in expected["runs"]}
    bound = {}
    for item in evidence["runs"]:
        require(isinstance(item, dict) and isinstance(item.get("timing_sha256"), str), "缺少回放标识")
        key = item["timing_sha256"]
        run = pending.pop(key, None)
        require(run and "resources" in item and signature(dict(item, resources=[])) == signature(run),
                "证据包含重复、未知或被改动的回放场景")
        bound[key] = _resources(run, item["resources"])
    require(not pending, "资源证据未覆盖全部回放")
    return [bound[r["timing_sha256"]] for r in expected["runs"]]


def assess(results, evidence=None, gap=0.05):
    """Return per-run decisions and thresholds, never a pooled distribution."""
    require(type(gap) in (float, int) and 0 < gap < 1, "剩余降幅目标须介于 0 和 1 之间")
    expected = template(results)
    terms = _bind(expected, expected if evidence is None else evidence)
    rows = []
    for result, resources in zip(results, terms):
        alpha = result["interval_alpha"]
        require(type(alpha) in (float, int) and 0 < alpha < 1, "原确认轮的显著性水平无效")
        alpha /= len(results)
        case = dict(result["case"], resources=resources)
        try:
            judge = evaluate(case, gap=gap, min_gain=case["context"].get("min_gain", 0.02), alpha=alpha)
            # Also catch an overflowing derived ratio, even for finite terms.
            if judge["reference_ratio"] is not None:
                require(positive(judge["reference_ratio"]), "经验参照比值无效")
        except ArithmeticError as exc:
            raise ValueError("资源模型的数值范围无效") from exc
        ci = judge["timing_us"]["interval"]
        intervals = [ci] + [t[k]["interval"] for t in judge["trials"] for k in ("base_us", "candidate_us")]
        # The first threshold is needed for NEAR_BOUND. The second is the
        # largest value that would not overlap any measured interval.
        rows.append(dict(judge=judge, alpha=alpha, required_us=(1 - gap) * ci[1] if ci else None,
                         compatible_us=min(x[0] for x in intervals) if all(intervals) else None))
    return rows
