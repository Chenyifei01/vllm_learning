"""Decide whether the follow-up can replace the original FlashAttention winner."""

import math

from ..evaluator import require
from ..judge import read_case
from ..offline.agent import sha
from . import frontier, limits
from .export import solution_files
from .plan import save, signature


def _environment(record, count):
    root, design, result = record
    config = read_case(root / "config.json")
    checks = read_case(root / "checks.json")
    builds = [checks["entries"][str(i)].get("build") for i in range(count)]
    require(all(builds), "后续实验必须保留全部原候选的构建")
    # The plan, holdout ordering and retained kernel may change in the larger search.
    config.pop("plan", None)
    config.setdefault("min_gain", 0.02)
    # Block count is a property of a particular candidate. A different
    # partition requires REVIEW, and cannot count as an alpha-only win.
    require(result["case"]["context"]["blocks"] == design["variants"][result["version"]]["blocks"],
            "确认计时的分块数与保留版本不一致")
    context = {k: v for k, v in result["case"]["context"].items()
               if k not in {"build", "blocks", "round", "order_sha256"}}
    context.setdefault("min_gain", 0.02)
    return signature([config, context, checks["meta"], builds])


def _match(parent, child):
    old, new = parent[1], child[1]
    controls = [dict(v, alpha_fused=False) for v in old["variants"]]
    expected = dict(old, experiment="attention_alpha", variants=controls)
    require(len(new["variants"]) > len(controls)
            and signature(dict(new, variants=new["variants"][:len(controls)])) == signature(expected),
            "后续实验须使用相同场景和 attention_alpha 规格，并完整保留原候选源码")
    require(_environment(parent, len(controls)) == _environment(child, len(controls)),
            "两轮实验的输入、构建、设备或计时条件不同")


def _group_signature(records, report):
    # Bind screening and earlier confirmations too, even if their summaries agree.
    paths = [root / "timing-digests.json" for root, _, _ in records]
    return signature([report, [read_case(path) if path.is_file() else None for path in paths]])


def _paired(previous, run):
    # effects uses the previous version as denominator in each follow-up pair.
    effect = next((e for e in run["effects"] if e["version"] == previous), None)
    isolated = bool(effect and effect["single"] and effect["changed"] == ["alpha_fused"]
                    and run["parameters"].get("alpha_fused") is True)
    ci = effect["interval"] if effect else None
    threshold = run["min_gain"]
    passed = bool(isolated and ci and ci[0] > threshold and not math.isclose(ci[0], threshold, abs_tol=1e-12))
    profile = next(p for p in run["profiles"] if p["version"] == run["version"])
    return dict(seed=run["seed"], version=run["version"], min_gain=threshold, alpha=run["alpha"],
                changed=effect["changed"] if effect else [], single_alpha=isolated,
                pairs=effect["pairs"] if effect else 0, reduction=effect["reduction"] if effect else None,
                interval=ci, passed=passed, profile_issue=bool(profile["issue"]))


def _decision(previous, follow, rows):
    if follow["decision"] != "SEARCH_ONLY" or not follow["comparison"]["stable"]:
        return "REVIEW", "后续实验尚未稳定收敛，暂时保留原版。" + follow["advice"]
    if all(r["version"] == previous for r in rows):
        return "KEEP", "两个种子都再次选中原版，保留原实现。"
    if any(r["profile_issue"] for r in rows):
        return "REVIEW", "后续版本的采集有异常，保留原版并复核采集。"
    if not all(r["single_alpha"] for r in rows):
        return "REVIEW", "后续胜者与原版缺少只改变 alpha_fused 的对照，保留原版并单独复测。"
    if all(r["passed"] for r in rows):
        return "ADOPT", "两个种子的单项配对降幅下界均超过换版门槛，建议采用后续版本。"
    if all(r["interval"] and r["interval"][1] <= r["min_gain"] for r in rows):
        return "KEEP", "两个种子的单项配对降幅上界均未超过门槛，保留原版。"
    return "REVIEW", "两个种子尚未同时证明收益超过门槛，暂时保留原版并独立复测。"


def _render(data):
    lines = ["# FlashAttention 行修正系数实验选型", "",
             f"**{data['decision']}**　{data['advice']}", "",
             f"原版为 v{data['parent_version']}，建议使用 **v{data['selected_version']}**。", "",
             "交付文件为 [算子](selected/solution.py) 和 [独立精度测试](selected/test_solution.py)。"
             "在已验证的单卡环境下执行 `python -B selected/test_solution.py`。", "",
             "每对降幅按后续实验中的 1 − 候选耗时 / 原版耗时计算。各种子分别采用校正后的区间。"
             "仅在胜者稳定、只改变 alpha_fused 且每个降幅下界严格超过门槛时换版。", "",
             "|种子|后续胜者|变化|配对数|降幅中位数|降幅区间|门槛|单项达标|",
             "|---:|---|---|---:|---:|---|---:|---|"]
    for row in data["runs"]:
        interval = " – ".join(f"{x:.3%}" for x in row["interval"]) if row["interval"] else "—"
        gain = f"{row['reduction']:.3%}" if row["reduction"] is not None else "—"
        change = "、".join(row["changed"]) or "—"
        lines.append(f"|{row['seed']}|v{row['version']}|{change}|{row['pairs']}|{gain}|{interval}|"
                     f"{row['min_gain']:.1%}|{'是' if row['passed'] else '否'}|")
    return "\n".join(lines) + "\n"


def analyze(parents, children, *, out=None, verify=None):
    """Replay both two-seed searches. Only the child's paired holdouts measure the gain."""
    require(len(parents) == len(children) == 2 and not (out and verify), "两轮实验各需两个种子，新建与复核互斥")

    def load(roots):
        return sorted(frontier.checked_runs(roots), key=lambda r: r[2]["case"]["context"]["seed"])

    original, extra = load(parents), load(children)
    parent, _ = frontier._build(original, None)
    require(parent["next_experiment"] == "attention_alpha", "原实验未满足 attention_alpha 的跟进条件")
    follow, _ = frontier._build(extra, None)
    require([r["seed"] for r in parent["runs"]] == [r["seed"] for r in follow["runs"]],
            "两轮实验的输入种子不匹配")
    seen = set()
    for first, second in zip(original, extra):
        _match(first, second)
        for record in (first, second):
            limits.require_new_measurements(record[2]["case"], seen)

    previous = parent["runs"][0]["version"]
    rows = [_paired(previous, run) for run in follow["runs"]]
    decision, advice = _decision(previous, follow, rows)
    chosen = extra if decision == "ADOPT" else original
    files = solution_files(*chosen[0][1:])
    require(files == solution_files(*chosen[1][1:]), "两个种子的交付文件不一致")
    report = dict(schema="tl-selection-v1", experiment=parent["next_experiment"],
                  parent_sha256=_group_signature(original, parent), follow_up_sha256=_group_signature(extra, follow),
                  selected_from="child" if decision == "ADOPT" else "parent",
                  files_sha256={k: sha(v) for k, v in files.items()},
                  parent_version=previous, selected_version=rows[0]["version"] if decision == "ADOPT" else previous,
                  runs=rows, decision=decision, advice=advice)
    markdown = _render(report)
    if out:
        out.mkdir(parents=True, exist_ok=False)
        (out / "selected").mkdir()
        for name, data in files.items():
            (out / "selected" / name).write_bytes(data)
        save(out / "selection.json", report)
        (out / "report.md").write_text(markdown, encoding="utf-8")
    if verify:
        require(signature(read_case(verify / "selection.json")) == signature(report)
                and all((verify / "selected" / k).read_bytes() == v for k, v in files.items())
                and (verify / "report.md").read_text(encoding="utf-8") == markdown,
                "选型记录、交付文件或报告与原始证据复算结果不同")
    return report
