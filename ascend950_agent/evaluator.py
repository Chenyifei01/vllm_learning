"""Single-case performance decisions for Ascend 950. No device or LLM required."""

import hashlib
import json
import math
from collections import Counter
from statistics import median


DIRECTIONS = {"algorithm", "tiling", "pipeline"}
ORDERED_PROTOCOL = "ordered-v1"
MODES = {"SIMD", "SIMT", "SIMD+SIMT", "CUBE", "MIX"}
SIZES = {"int8": 1, "fp8": 1, "bf16": 2, "fp16": 2, "fp32": 4, "int32": 4, "int64": 8}
REQUIRED = ("soc", "device", "operator", "shape", "dtype", "layout", "mode",
            "cache", "frequency", "scope", "inputs", "golden", "build")
# Ascend C Reg theoretical throughput, single instruction, elements/cycle.
# https://asc.gitcode.com/api/appendix/reg_vector_compute_interface_theoretical_perf_summary.html
VF_RATES = {
    "Add": {"bf16": 128, "fp16": 128, "fp32": 64},
    "Mul": {"fp16": 128, "fp32": 64},
    "Exp": {"fp16": 16, "fp32": 16},
    "Sqrt": {"fp16": 16, "fp32": 16},
    "Ln": {"fp16": 16, "fp32": 16},
    "Div": {"fp16": 16, "fp32": 16},
    "LoadAlign.contiguous": {"b16": 128, "b32": 64},
    "LoadAlign.strided": {"b16": 64, "b32": 32},
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def valid_text(value):
    return isinstance(value, str) and value.strip().lower() not in {"", "unknown", "na", "n/a", "待补"}


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def context_id(case):
    """Join key for evidence, not proof that the measurements are authentic."""
    identity = [case["id"], case["context"], case.get("tensors", [])]
    data = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def check_bindings(case, gaps):
    ctx, key = case["context"], context_id(case)
    if case["origin"] == "board" and (
        ctx.get("device") == "simulated" or
        any(t.get("reviewer") == "demo" for t in case.get("resources", []))
    ):
        gaps.append("不能使用示例设备或示例复核记录提交实板结果")
    records = [("verification", case.get("verification", {})), ("timing", case.get("timing", {}))]
    records.extend(("resource", item) for item in case.get("resources", []))
    records.extend(("trial", item) for item in case.get("search", {}).get("trials", []))
    for label, record in records:
        if "context_id" in record:
            require(record["context_id"] == key, f"{label} 与冻结场景不一致")
        elif case["origin"] == "board":
            gaps.append(f"{label} 缺少 context_id，无法绑定实板证据")
        for field in ctx.keys() & record.keys():
            if label == "trial" and field == "build":
                continue
            require(ctx[field] == record[field], f"{label} 的 {field} 与场景不一致")
    return key


def median_interval(values, alpha=0.05):
    """Exact binomial order-statistic interval under independent sampling."""
    require(all(type(x) in (int, float) and math.isfinite(x) for x in values), "样本必须是有限数值")
    xs = sorted(values)
    n = len(xs)
    stats = {"n": n, "median": median(xs) if n else None, "interval": None}
    if n < 12:
        return stats
    # P(median outside [X_(k), X_(n-k+1)]) <= 2 * P(Bin(n,1/2) < k).
    mass, tail, denom = 1, 0, 1 << n
    for i in range(n // 2):
        tail += mass
        if 2 * tail / denom > alpha:
            break
        stats.update(interval=[xs[i], xs[-1-i]], coverage=1 - 2 * tail / denom)
        mass = mass * (n - i) // (i + 1)
    return stats


def traffic(tensors):
    """Logical bytes in the specified semantics and in this kernel, not HBM counters."""
    require(isinstance(tensors, list), "tensors 必须为列表")
    result = {"read": 0, "write": 0, "plan_read": 0, "plan_write": 0}
    for t in tensors:
        io, dtype, shape = t["io"], t["dtype"], t["shape"]
        require(io in ("read", "write") and dtype in SIZES, "检查张量的 io 与 dtype")
        require(isinstance(shape, list) and all(type(d) is int and d > 0 for d in shape),
                "张量维度必须为正整数")
        passes = t.get("passes", 1)
        require(type(passes) is int and passes >= 1, "passes 必须为正整数")
        size = math.prod(shape) * SIZES[dtype]
        result[io] += size
        result["plan_" + io] += size * passes
    result["logical_bytes"] = result["read"] + result["write"]
    result["plan_bytes"] = result["plan_read"] + result["plan_write"]
    return result


def vf_plan(terms, ctx):
    """Idealized issue time per instruction class, not a minimum for the operator."""
    rows = []
    for v in terms:
        require(ctx["mode"] in {"SIMD", "SIMD+SIMT", "MIX"}, "Reg 指令仅适用于 SIMD 部分")
        require(positive(ctx.get("mhz")) and type(ctx.get("aiv")) is int and ctx["aiv"] > 0,
                "VF 模型需要实测 AIV 时钟 MHz 和可用 AIV 数")
        op, dtype, elements = v["op"], v["dtype"], v["elements"]
        rate = VF_RATES.get(op, {}).get(dtype)
        require(rate is not None, f"不支持的 Reg 指令组合 {op}/{dtype}，勿用其它精度代替")
        require(type(elements) is int and elements > 0, "需要该类指令合计处理的元素数")
        cores = ctx["aiv"]
        longest = v.get("max_core_elements", (elements + cores - 1) // cores)
        require(type(longest) is int and longest <= elements <= longest * cores, "最重核工作量不合理")
        cycles = (longest + rate - 1) // rate
        rows.append({"kind": "plan", "resource": f"VF.{op}.{dtype}", "work": elements,
                     "unit": "element", "max_core_elements": longest, "elements_per_cycle": rate,
                     "us": cycles / ctx["mhz"], "source": "Ascend C Reg 单指令理论吞吐"})
    return rows


def resource_times(terms, ctx, io):
    """Each row must constrain the whole case or give an independent lower bound."""
    rows = []
    for term in terms:
        kind, resource = term["kind"], term["resource"]
        require(kind in {"bound", "reference", "plan"}, "未知的模型类型")
        require(valid_text(resource) and valid_text(term["source"]), "资源和来源不能为空")
        require(term["soc"] == ctx["soc"], "资源参数与目标 SoC 不一致")
        require(term["scope"] == ctx["scope"] and term["cache"] == ctx["cache"],
                "资源模型与计时范围或缓存条件不一致")
        work, rate = term["work"], term["per_us"]
        if isinstance(work, str):
            require(kind != "bound", "逻辑张量流量不能自动用作物理下界")
            require(work in io and term["unit"] == "B", "流量引用必须为已知字节项")
            require(not work.startswith("plan_") or kind == "plan", "实际方案工作量仅用于方案模型")
            work = io[work]
        require(positive(work) and positive(rate) and valid_text(term["unit"]), "检查工作量、单位和每微秒吞吐")
        if kind == "bound":
            require(term.get("basis") == "physical" and
                    all(valid_text(term.get(k)) for k in ("necessity", "capacity", "reviewer")),
                    "严格下界需要必要性论证、物理上界依据和复核人，微基准请用 reference")
        us = work / rate
        require(positive(us), "无法换算耗时")
        if "interval_us" in term:
            low, high = term["interval_us"]
            require(kind == "reference" and positive(low) and positive(high) and
                    low <= us * (1 + 1e-12) and us <= high * (1 + 1e-12), "参照区间无效")
        rows.append({**term, "work": work, "us": us})
    return rows


def paired_trials(search, ctx, alpha, min_gain):
    """Fresh paired blocks, always compared with this same incumbent."""
    results = []
    seen = set()
    for trial in search.get("trials", []):
        build, direction = trial["build"], trial["direction"]
        require(valid_text(build) and build not in seen and build != ctx["build"], "候选构建重复或缺失")
        seen.add(build)
        require(direction in DIRECTIONS | {"control"} and trial["base"] == ctx["build"],
                "检查候选方向与对照版本")
        require(type(trial.get("correct")) is bool, "候选须明确标注正确性")
        if not trial["correct"]:
            continue
        require(valid_text(trial.get("record")), "缺少配对实验记录")
        gains, bases, candidates = [], [], []
        for base, candidate in trial["pairs_us"]:
            require(positive(base) and positive(candidate), "配对的两个耗时均需为正数")
            bases.append(base)
            candidates.append(candidate)
            gains.append((base - candidate) / base)
        stats = median_interval(gains, alpha)
        ci = stats["interval"]
        decision = "UNRESOLVED"
        if ci and ci[0] > min_gain and not math.isclose(ci[0], min_gain, abs_tol=1e-12):
            decision = "BETTER"
        elif ci and ci[1] < min_gain and not math.isclose(ci[1], min_gain, abs_tol=1e-12):
            decision = "BELOW_TARGET"
        results.append({"build": build, "direction": direction, "record": trial["record"],
                        "base_us": median_interval(bases, alpha),
                        "candidate_us": median_interval(candidates, alpha),
                        "gain": stats, "decision": decision})
    return results


def ordered_drift(timing, search):
    """Check for slow changes hidden when interleaved trials are regrouped."""
    ordered = timing["ordered_baselines_us"]
    require(isinstance(ordered, list) and all(positive(t) for t in ordered),
            "ordered_baselines_us 必须为正的微秒数列表")
    expected = Counter(timing.get("samples_us", []))
    for trial in search.get("trials", []):
        for base, _ in trial.get("pairs_us", []):
            require(positive(base), "时序对照耗时必须为正数")
            expected[base] += 1
    require(Counter(ordered) == expected, "时序基线与独立计时、配对对照的样本或次数不一致")
    n, threshold = len(ordered), 0.05
    if n < 20:
        return dict(status="INSUFFICIENT", n=n, threshold=threshold)
    window = n // 4
    first, last = median(ordered[:window]), median(ordered[-window:])
    ratio = max(first, last) / min(first, last)
    require(math.isfinite(ratio), "时序基线的首尾差异无法计算")
    return dict(status="DRIFT" if ratio > 1 + threshold else "OK", n=n, threshold=threshold,
                window=window, first_us=first, last_us=last, spread=ratio - 1)


def search_action(result, search):
    state, trials = result["bound_status"], result["trials"]
    if state == "INVALID":
        return "REJECT", "先修复精度、越界或输出语义问题。"
    if state == "MODEL_CONFLICT":
        return "AUDIT_MODEL", "复核必要工作量、单位、芯片范围、计时边界和缓存条件。"
    if result.get("ordered_drift", {}).get("status") == "DRIFT":
        return "REMEASURE", "基线首尾两段发生漂移，先核对频率、预热和设备占用，再独立复测。"
    if search.get("budget_exhausted") is True:
        return "BUDGET_EXHAUSTED", "保存已验证版本和未决问题，预算不提供最优性证据。"
    if result["evidence_gaps"]:
        return "COLLECT_EVIDENCE", "补全证据后用冻结的版本独立复测。"
    if state == "BOUND_OVERLAP":
        return "REMEASURE", "耗时区间跨过物理下界，先复核条件再增加独立批次。"
    if trials and search.get("paired_holdout") is not True:
        return "REMEASURE", "对固定候选随机交替 A/B，使用独立于搜索的确认数据。"
    if result["baseline_drift"]:
        return "REMEASURE", "同一基线的独立计时与配对计时区间分离，核对频率、缓存和环境漂移。"
    if any(t["decision"] == "BETTER" for t in trials):
        return "VALIDATE_CANDIDATE", "存在可重复的收益，先复验候选的全量精度与关键场景。"
    if any(t["decision"] == "UNRESOLVED" for t in trials):
        return "REMEASURE", "候选收益区间仍可能超过收益门槛，增加独立配对批次。"
    if state == "NEAR_BOUND" and not search.get("pending"):
        return "STOP_NEAR_BOUND", "达到预设的剩余耗时降幅上限目标。"
    if search.get("pending"):
        return "CONTINUE", "优先验证尚未排除的优化假设。"
    # Composite controls can falsify a stop, but cannot certify a direction.
    covered = {t["direction"] for t in trials} & DIRECTIONS
    if covered == DIRECTIONS and search.get("pending") == []:
        return "STOP_SEARCH", "已登记方向均未达到最小收益，仅停止本轮搜索。"
    if sum(t["direction"] in DIRECTIONS for t in trials) >= 3 and covered != DIRECTIONS:
        return "REPLAN", "同类尝试已停滞，改变算法、分核或流水组织。"
    return "CONTINUE", "验证最可能缩短关键路径的假设，补齐跨方向对照。"


def evaluate(case, *, gap=0.05, min_gain=0.02, alpha=0.05):
    """One exact deployment scenario. The input is a scoped evidence declaration."""
    require(0 < gap < 1 and 0 < min_gain < 1 and 0 < alpha < 1, "检查阈值范围")
    ctx = case["context"]
    require(ctx.get("min_gain", min_gain) == min_gain, "换版门槛与冻结场景不符，请检查 min_gain")
    require(valid_text(case["id"]) and case["origin"] in ("demo", "board"), "检查用例名和来源")
    require(ctx["soc"] in {"Ascend950PR", "Ascend950DT"}, "需明确指定 Ascend950PR 或 Ascend950DT")
    require(ctx["mode"] in MODES, "不支持的执行模式")
    require(ctx["cache"] in {"cold", "warm", "rotating", "production", "unknown"}, "检查缓存条件")
    gaps = [f"缺少 context.{key}" for key in REQUIRED if not valid_text(ctx.get(key))]
    key = check_bindings(case, gaps)
    for core in ("aiv", "aic"):
        count = ctx.get(core)
        needed = ctx["mode"] in ({"MIX", "CUBE"} if core == "aic" else MODES - {"CUBE"})
        if needed and not (type(count) is int and count > 0):
            gaps.append(f"缺少可用 {core.upper()} 数量")
    check, timing = case.get("verification", {}), case.get("timing", {})
    if check.get("passed") is not True or not valid_text(check.get("record")):
        gaps.append("缺少同版本的 golden、边界及内存安全验证记录")
    if timing.get("independent") is not True or timing.get("holdout") is not True or not valid_text(timing.get("record")):
        gaps.append("需要独立预热后的留出批次及计时记录")
    samples = timing.get("samples_us", [])
    require(isinstance(samples, list) and all(positive(t) for t in samples), "耗时需为正的微秒数列表")
    stats = median_interval(samples, alpha)
    ci = stats["interval"]
    if not ci:
        gaps.append("独立批次数不足，建议至少 20 批")
    io = traffic(case.get("tensors", []))
    rows = resource_times(case.get("resources", []), ctx, io)
    rows.extend(vf_plan(case.get("vf", []), ctx))
    models = {}
    for kind in ("bound", "reference", "plan"):
        group = [r for r in rows if r["kind"] == kind]
        if group:
            models[kind] = max(group, key=lambda r: r["us"])
    search = case.get("search", {})
    if "pending" in search:
        require(isinstance(search["pending"], list) and all(map(valid_text, search["pending"])),
                "pending 必须为待验证假设列表")
    trials = paired_trials(search, ctx, alpha, min_gain)
    baseline_drift = False
    if ci and search.get("paired_holdout") is True:
        baselines = [ci] + [t["base_us"]["interval"] for t in trials if t["base_us"]["interval"]]
        baseline_drift = max(low for low, _ in baselines) > min(high for _, high in baselines)
    warnings = []
    if ctx.get("baseline_protocol") == ORDERED_PROTOCOL:
        require("ordered_baselines_us" in timing, "冻结场景要求保留时序基线")
    ordered = ordered_drift(timing, search) if "ordered_baselines_us" in timing else None
    if ordered and ordered["status"] == "DRIFT":
        baseline_drift = True
        warnings.append(f"基线首尾各 {ordered['window']} 组中位数为 {ordered['first_us']:.4g} 和 "
                        f"{ordered['last_us']:.4g} μs，差异 {ordered['spread']:.2%} 超过 5%。")
    elif ordered and ordered["status"] == "INSUFFICIENT":
        warnings.append("时序基线不足 20 组，未检查首尾漂移。")
    if io["plan_bytes"] > io["logical_bytes"]:
        warnings.append("存在额外逻辑搬运，验证驻留或重排能否减少重读，勿直接按字节比预测耗时。")
    state, remaining, ref_ratio = "NO_BOUND", None, None
    if check.get("passed") is False:
        state = "INVALID"
    elif gaps:
        state = "INSUFFICIENT_EVIDENCE"
    elif "bound" in models:
        lower = models["bound"]["us"]
        intervals = [ci]
        if search.get("paired_holdout") is True:
            intervals += [t[field]["interval"] for t in trials for field in ("base_us", "candidate_us")
                          if t[field]["interval"]]
        if any(high < lower for _, high in intervals):
            state = "MODEL_CONFLICT"
        elif any(low < lower for low, _ in intervals):
            state = "BOUND_OVERLAP"
        elif baseline_drift:
            state = "INSUFFICIENT_EVIDENCE"
        else:
            remaining = 1 - lower / ci[1]
            state = "NEAR_BOUND" if lower >= (1 - gap) * ci[1] else "GAP_UNRESOLVED"
    reference_status = "UNAVAILABLE"
    if "reference" in models and not gaps and not baseline_drift:
        ref = models["reference"]["us"]
        ref_low, ref_high = models["reference"].get("interval_us", (ref, ref))
        ref_ratio = ref / stats["median"]
        if ref_low > ci[1]:
            reference_status = "REFERENCE_BEATEN"
            warnings.append("实测快于经验参照，请重做同条件标定。")
        elif ref_high > ci[0]:
            reference_status = "OVERLAP"
        elif ref_low >= (1 - gap) * ci[1]:
            reference_status = "NEAR_REFERENCE"
        else:
            reference_status = "BELOW_REFERENCE"
    if "bound" not in models:
        warnings.append("缺少经过复核的物理下界，无法给出剩余耗时降幅上限。")
    if case.get("vf"):
        warnings.append("VF 为当前 SIMD 方案的单类指令吞吐估算，未计单双发、依赖、掩码和流水开销。")
    result = {
        "id": case["id"], "origin": case["origin"], "context": ctx, "context_id": key, "timing_us": stats,
        "records": {"timing": timing.get("record"), "verification": check.get("record")},
        "traffic": io, "resources": rows, "dominant": models, "trials": trials,
        "bound_status": state, "remaining_reduction_upper": remaining,
        "reference_status": reference_status, "reference_ratio": ref_ratio,
        "evidence_gaps": gaps, "warnings": warnings, "pending": search.get("pending"),
        "baseline_drift": baseline_drift,
        "eligible_near_bound": state == "NEAR_BOUND" and case["origin"] == "board",
    }
    if ordered is not None:
        result["ordered_drift"] = ordered
    result["search_action"], result["advice"] = search_action(result, search)
    return result
