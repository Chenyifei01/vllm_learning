"""Post-search evidence for verified TileLang runs. No generated code is executed."""
from ..evaluator import require
from ..judge import read_case
from . import effects, feedback, limits, overlap
from .compare import checked_runs, comparison, fastest
from .plan import MIXED, save, signature
from .policy import promotion_checks


def _workload(design, result):
    v = design["variants"][result["version"]]
    traffic = result["judge"]["traffic"]
    us = result["judge"]["timing_us"]["median"]
    data = dict(traffic, passes={t["name"]: t.get("passes", 1) for t in result["case"]["tensors"]},
                logical_gb_s=traffic["logical_bytes"] / (1000 * us),
                plan_gb_s=traffic["plan_bytes"] / (1000 * us))
    if design["kind"] in MIXED:
        if design.get("query_schedule"):
            data["query_schedule"] = design["query_schedule"]
        data["routes"] = {k: v[k] for k in ("gm_to_l1_bytes", "gm_to_ub_bytes", "ub_to_gm_bytes",
                                             "l0c_to_ub_bytes", "ub_to_l1_bytes")}
        require(v["gm_to_l1_bytes"] + v["gm_to_ub_bytes"] == traffic["plan_read"]
                and v["ub_to_gm_bytes"] == traffic["plan_write"], "MIX 计划搬运量与读写遍数不一致")
        # Two FLOPs per multiply-add. Attention has QK and PV, both with D=128.
        flops = 2 * design["m"] * design["n"] * (256 if design["kind"] == "attention" else design["k"])
        data.update(gemm_flops=flops, gemm_tflops=flops / (us * 1e6))
    return data


def _profile(root, design, i):
    folder = root / f"profile-v{i}"
    diag = read_case(folder / "diagnosis.json")
    metrics = diag["metrics"]
    out = dict(version=i, digest=signature(diag), issue=diag["issue"], warnings=diag["warnings"],
               retry="first_attempt" in diag, attempts=1 + len(diag.get("prior_attempts", []))
               if "prior_attempts" in diag else 1 + int("first_attempt" in diag), metrics=metrics, windows=None)
    if design["kind"] in MIXED and not out["issue"]:
        try:
            out["windows"] = overlap.analyze(folder, design["variants"][i]["blocks"])
        except (ArithmeticError, ValueError) as exc:
            # A malformed optional column must not become a time estimate.
            out["issue"] = f"本次采集无法计算同窗区间。{exc}"
    return out


def _window_changes(profiles, version):
    if version == 0:
        return {}
    a, b = (next(p["windows"] for p in profiles if p["version"] == i) for i in (0, version))
    changes = {}
    for role in ("aic", "aiv"):
        if a and b and a[role]["rows"] == b[role]["rows"] and a[role]["pipes"] == b[role]["pipes"]:
            lo, hi = a[role]["uncovered_us"]
            new_lo, new_hi = b[role]["uncovered_us"]
            changes[role] = [lo - new_hi, hi - new_lo]
    return changes


def _run(record, assessment):
    root, design, result = record
    judge = assessment["judge"]
    v = result["version"]
    variant = design["variants"][v]
    keys = ("mode", "blocks", "tile", "width", "stages", "threads", "normalize", "reuse",
            "fused", "reciprocal", "alpha_fused")
    # Only sites checked by replay() may enter the diagnostic comparison.
    sites = {0, v}
    if read_case(root / "config.json").get("protocol") == feedback.PROTOCOL:
        sites.add(read_case(root / "feedback.json")["winner"])
    profiles = [_profile(root, design, i) for i in sorted(sites)]
    min_gain = judge["context"].get("min_gain", 0.02)
    pairs = {int(t["build"].rsplit("/v", 1)[1]): t["pairs_us"]
             for t in result["case"]["search"]["trials"]}
    promotions = promotion_checks(result["rounds"][:-1], v, pairs, assessment["alpha"], min_gain)
    return dict(seed=judge["context"]["seed"], version=v, best_paired=fastest(result),
                parameters={k: variant[k] for k in keys if k in variant},
                context_id=judge["context_id"], result_sha256=signature(result),
                min_gain=min_gain, promotions=promotions,
                timing_digests=(root / "timing-digests.json").is_file(),
                original_action=result["judge"]["search_action"], joint_action=judge["search_action"],
                bound_status=judge["bound_status"], remaining_upper=judge["remaining_reduction_upper"],
                reference_status=judge["reference_status"], reference_ratio=judge["reference_ratio"],
                dominant=judge["dominant"], timing_us=judge["timing_us"], alpha=assessment["alpha"],
                required_us=assessment["required_us"], compatible_us=assessment["compatible_us"],
                warnings=judge["warnings"], gaps=judge["evidence_gaps"], pending=judge["pending"],
                drift=judge["baseline_drift"], candidates=len(design["variants"]), passed=len(result["valid"]),
                effects=effects.summarize(design, dict(result, interval_alpha=assessment["alpha"], judge=judge)),
                profiles=profiles, uncovered_reduction_us=_window_changes(profiles, v),
                work=_workload(design, result))


def _decision(runs, cross):
    if any(r["bound_status"] == "MODEL_CONFLICT" for r in runs):
        return "AUDIT_MODEL", "确认样本与物理下界冲突。复核必要工作量、容量依据、单位和设备范围。"
    if any(r["bound_status"] == "BOUND_OVERLAP" or r["drift"] for r in runs):
        return "REMEASURE", "存在时序漂移或区间跨越物理下界。复核计时环境并独立复测。"
    if any(not r["timing_digests"] or r["gaps"] or r["compatible_us"] is None for r in runs):
        return "COLLECT_EVIDENCE", "缺少逐批计时摘要、完整区间或绑定证据，暂缓跨轮结论。"
    if any(not p["passed"] for r in runs for p in r["promotions"]):
        return "REMEASURE", "精调换版的配对降幅下界未在全部运行中超过门槛，需保留原版并独立复测。"
    if any(r["joint_action"] not in {"STOP_SEARCH", "STOP_NEAR_BOUND"} or r["pending"] for r in runs):
        return "OPEN", "联合区间复算未满足停止条件。按各轮行动复测、补齐对照或处理失败候选。"
    if cross is None or cross["distinct_seeds"] < 2:
        return "REPEAT", "需要另一独立种子检验选型和时延是否可复现。"
    if not cross["stable"]:
        return "REMEASURE", cross["advice"]
    if all(r["bound_status"] == "NEAR_BOUND" for r in runs):
        return "NEAR_BOUND", "按提交的物理依据和当前协议，各轮的剩余时延降幅上限均不超过 5%。"
    if all(r["bound_status"] == "GAP_UNRESOLVED" for r in runs):
        return "GAP_UNRESOLVED", "现有下界不足以证明剩余降幅不超过 5%。不能据此承诺还有同等实际收益。"
    return "SEARCH_ONLY", "仅在本次候选中稳定收敛。缺少覆盖全部运行且足够紧的物理下界。"


def _next(design, runs, state):
    if state not in {"SEARCH_ONLY", "GAP_UNRESOLVED"} or design["kind"] != "attention":
        return None
    if design.get("experiment"):
        return None
    for r in runs:
        winner = next(p for p in r["profiles"] if p["version"] == r["version"])
        matched = next((x for x in r["effects"] if x["single"] and x["changed"] == ["fused"]), None)
        if (winner["issue"] or not r["parameters"]["fused"] or not matched
                or not matched["interval"] or matched["interval"][0] <= 0):
            return None
    return "attention_alpha"


def _build(records, evidence):
    cross = comparison(records) if len(records) > 1 else None
    results = [row[2] for row in records]
    terms = limits.template(results) if evidence is None else evidence
    runs = [_run(row, score) for row, score in zip(records, limits.assess(results, terms))]
    state, advice = _decision(runs, cross)
    _, design, _ = records[0]
    consistent = state in {"NEAR_BOUND", "SEARCH_ONLY", "GAP_UNRESOLVED"}
    remaining = [r["remaining_upper"] for r in runs]
    report = dict(schema="tl-frontier-v1", kind=design["kind"], operator=design["query"]["operator"],
                  target=0.05, evidence_sha256=signature(terms), comparison=cross, runs=runs,
                  decision=state, advice=advice, next_experiment=_next(design, runs, state),
                  required_us=max(r["required_us"] for r in runs) if consistent else None,
                  compatible_us=min(r["compatible_us"] for r in runs) if consistent else None,
                  remaining_upper=max(remaining) if consistent and None not in remaining else None)
    return report, terms


def analyze(roots, *, evidence=None, out=None, verify=None):
    """Rebuild and optionally save or verify the complete offline analysis."""
    from .frontier_report import render
    require(roots and not (out and verify), "需要回放目录，新建与复核不能同时使用")
    records = checked_runs(roots)
    if verify and evidence is None:
        evidence = read_case(verify / "limits.json")
    report, terms = _build(records, evidence)
    files = {"frontier.json": report, "limits.json": terms}
    if report["next_experiment"]:
        files["next-spec.json"] = dict(read_case(roots[0] / "spec.json"), experiment=report["next_experiment"])
    markdown = render(report)
    if out:
        out.mkdir(exist_ok=False, parents=True)
        for name, data in files.items():
            save(out / name, data)
        (out / "report.md").write_text(markdown, encoding="utf-8")
    if verify:
        require(all(signature(read_case(verify / name)) == signature(data) for name, data in files.items())
                and (verify / "next-spec.json").exists() == ("next-spec.json" in files)
                and (verify / "report.md").read_text(encoding="utf-8") == markdown,
                "分析报告、证据或后续规格与复算不同")
    return report
