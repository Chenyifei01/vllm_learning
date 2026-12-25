"""Describe the retained version against each control in the final holdout."""

from statistics import median

from ..evaluator import median_interval, positive, require
from .policy import direction


# Exclude only generated artifacts and consequences of tuning choices. New
# parameters must remain visible, even before the policy classifies them.
_DERIVED = {"id", "source", "symbol", "sha256", "routes", "ub_bytes", "l1_bytes", "l0c_bytes",
            "gm_to_l1_bytes", "gm_to_ub_bytes", "l0c_to_ub_bytes", "ub_to_l1_bytes", "ub_to_gm_bytes"}


def summarize(design, result):
    """Use replayed confirmation pairs. Positive reduction favors the retained version.

    The original decision still asks if the OTHER version can replace it.
    An algorithm direction may include both execution mode and thread count.
    """
    variants, valid = design["variants"], result["valid"]
    winner, alpha = result["version"], result["interval_alpha"]
    case, judge = result["case"], result["judge"]
    timing, search = case["timing"], case["search"]
    require(result["rounds"], "缺少确认轮次")
    last = result["rounds"][-1]
    record = f"confirm-{len(result['rounds']) - 1}.json"
    require(positive(alpha) and alpha < 1, "配对区间的显著性水平无效")
    require(type(winner) is int and winner in valid and 0 in valid and len(valid) == len(set(valid))
            and all(type(i) is int and 0 <= i < len(variants) and variants[i]["id"] == i for i in valid),
            "通过验证的版本列表无效")
    base = case["context"]["build"]
    require(timing["holdout"] is True and timing["independent"] is True and search["paired_holdout"] is True
            and timing["record"] == record and last["version"] == winner and base.endswith(f"/v{winner}")
            and judge["context_id"] == timing["context_id"], "需要最终保留版本的独立确认记录")

    decisions = {item["build"]: item for item in judge["trials"]}
    require(len(decisions) == len(judge["trials"]) == len(search["trials"]) == len(valid) - 1,
            "配对确认未完整覆盖通过验证的对照")
    others = [i for i in valid if i != winner]
    a = variants[winner]
    rows = []
    for i, trial in zip(others, search["trials"]):
        b, build = variants[i], trial["build"]
        role = direction(a, b)
        verdict = decisions.get(build)
        require(build.endswith(f"/v{i}") and verdict is not None and trial["base"] == base
                and trial["correct"] is True and trial["context_id"] == judge["context_id"]
                and trial["record"] == verdict["record"] == record
                and trial["direction"] == verdict["direction"] == role, "对照构建、方向或配对记录不匹配")
        pairs = trial["pairs_us"]
        require(isinstance(pairs, list) and pairs and len(pairs) == last["batches"] == verdict["gain"]["n"]
                and all(isinstance(p, (list, tuple)) and len(p) == 2
                        and positive(p[0]) and positive(p[1]) for p in pairs),
                "完整配对需要保留版本和对照版本各一个正耗时")
        stats = median_interval([1 - x / y for x, y in pairs], alpha)
        changed = sorted(k for k in (a.keys() | b.keys()) - _DERIVED
                         if k not in a or k not in b or a[k] != b[k])
        rows.append(dict(version=i, direction=role, changed=changed, pairs=len(pairs),
                         winner_us=median(x for x, _ in pairs), other_us=median(y for _, y in pairs),
                         reduction=stats["median"], interval=stats["interval"], decision=verdict["decision"],
                         single=role != "control" and len(changed) == 1))
    return rows
