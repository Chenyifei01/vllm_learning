"""Cross-run consistency checks. Never pool samples or promote a new winner."""
from ..evaluator import require
from ..judge import read_case
from .export import verify_export
from .plan import signature
from .replay import replay


def fastest(result):
    """Descriptive ranking only. Each contender has its own paired baseline."""
    ratios = {result["version"]: 1.0}
    for trial in result["judge"]["trials"]:
        i = int(trial["build"].rsplit("/v", 1)[1])
        ratios[i] = 1 - trial["gain"]["median"]
    return min(ratios, key=ratios.get)


def compare(roots):
    require(len(roots) >= 2, "至少提供两次独立运行")
    rows, experiments, fingerprints = [], set(), set()
    for root in roots:
        design, result = replay(root)
        verify_export(root, design, result)
        ctx = result["case"]["context"]
        fixed = {k: ctx[k] for k in ("device", "frequency", "cache", "scope", "repeats", "warmup")}
        checks = read_case(root / "checks.json")
        builds = {k: v.get("build") for k, v in checks["entries"].items()}
        fingerprints.add(signature([design, fixed, checks["meta"], builds]))
        record = signature(result["case"]["timing"])
        require(record not in experiments, "同一份计时不能重复计入")
        experiments.add(record)
        rows.append(dict(seed=ctx["seed"], version=result["version"], best_paired=fastest(result),
                         median_us=result["judge"]["timing_us"]["median"],
                         action=result["judge"]["search_action"], complete=result["complete"]))
    require(len(fingerprints) == 1, "算子、构建、设备或计时条件不同，不能合并判断")
    times = [r["median_us"] for r in rows]
    same = len({r["version"] for r in rows}) == 1
    spread = max(times) / min(times) - 1 if same else None
    stable = same and spread <= 0.05 and all(r["complete"] for r in rows)
    if not same:
        note = "胜出版本不同，固定条件后独立复测，保留各轮结果。"
    elif spread > 0.05:
        note = "同版本跨轮中位数差异超过 5%，核对频率、占用和预热后复测。"
    elif not stable:
        note = "仍有未完成的搜索或复验，请查看对应实验。"
    else:
        note = "给定候选集合内选择一致，未建立物理极限。"
    return dict(runs=rows, same_version=same, median_spread=spread, stable=stable,
                distinct_seeds=len({row["seed"] for row in rows}), advice=note)
