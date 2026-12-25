"""Reconstruct a run from immutable inputs. No generated Python is executed."""
import math
import re

from ..evaluator import require, valid_text
from ..judge import read_case
from ..offline.agent import sha
from . import feedback
from .debug import diagnose
from .pipeline import diagnostic
from .plan import MIXED, dataset, frozen_plan, signature, tolerances
from .policy import confirmation
from .pto_routes import verify_mix
from .softmax_contract import validate_row_check


def frozen_run(root):
    cfg = read_case(root / "config.json")
    design = frozen_plan(root, cfg["plan"])
    require(cfg.get("protocol", "pilot") in ("pilot", "tl950-v1", feedback.PROTOCOL), "未知实验版本")
    require((cfg.get("protocol") == feedback.PROTOCOL) == (design["kind"] in feedback.KINDS), "实验版本与算子不符")
    require(read_case(root / "plan.json") == design, "Golden、规格或设计不一致")
    require(type(cfg["seed"]) is int and 0 <= cfg["seed"] < 2**32 and
            type(cfg["batches"]) is int and 20 <= cfg["batches"] <= 128 and
            type(cfg["rounds"]) is int and 1 <= cfg["rounds"] <= 3 and
            valid_text(cfg["device"]) and valid_text(cfg["frequency"]), "冻结参数不合法")
    return cfg, design


def _measurements(root, cfg, design):
    def read(name):
        return read_case(root / (name + ".json"))

    settings = read("settings")
    design, expected_settings, pilot, pilot_checks = feedback.reconstruct(root, design, cfg, diagnostic)
    variants = design["variants"]
    order = expected_settings["order"]
    require(settings == expected_settings, "实验顺序与基线采集不符")
    checks = read("checks")
    meta, entries = checks["meta"], checks["entries"]
    mixed = design["kind"] in MIXED
    if mixed:
        require(meta.get("aic") == design["target"]["aic"] and meta["backend"] == "pto",
                "MIX 的 AIC 核数或后端不匹配")
    atol, rtol = tolerances(design)
    if pilot_checks is not None:
        require(meta == pilot_checks["meta"] and all(entries.get(k) == c for k, c in pilot_checks["entries"].items()),
                "探索与确认阶段的设备、构建或精度不同")
    require(meta["runtime_soc"] == cfg["chip"] and meta["runtime_soc"].split("_")[0] == design["target"]["soc"]
            and meta["backend"] == cfg["backend"] and cfg["backend"] in ("pto", "ascend")
            and meta["arch"] == cfg["arch"] == 3510 and meta["aiv"] == design["target"]["aiv"],
            "设备或后端不匹配")
    require(set(entries) == set(map(str, order)), "候选覆盖不完整")
    identities = []
    limits = []
    for seed in (cfg["seed"], (cfg["seed"] + 1) % 2**32):
        inputs, expected, identity = dataset(design, seed)
        identities.append(identity)
        limits.append(atol + rtol * max(abs(float(expected.min())), abs(float(expected.max()))))
        del inputs, expected

    def verify(check, index):
        error = check["max_abs"]
        if design["kind"] == "softmax":
            validate_row_check(check.get("row_check"), design["rows"])
        require(check["dataset"] == identities[index] and check["checked"] == design["size"]
                and check["atol"] == atol and check["rtol"] == rtol and check["guards"] is True
                and check["passed"] is True and check["mismatches"] == check["nonfinite"] == 0
                and check["first"] is None and math.isfinite(error) and 0 <= error <= limits[index]
                and re.fullmatch("[0-9a-f]{64}", check["output"]), "精度、输入或保护区记录异常")
        if error == 0:
            require(check["output"] == identities[index]["reference"], "零误差输出与参考摘要不一致")

    for i in order:
        entry, variant = entries[str(i)], variants[i]
        require(sha((root / f"v{i}.py").read_bytes()) == variant["sha256"], "候选源文件已改变")
        if entry["status"] == "compile_error":
            log = (root / f"compile-v{i}.log").read_text(encoding="utf-8")
            require(diagnose("compile", log) == entry["diagnosis"] and
                    entry["diagnosis"]["action"] == "skip_candidate", "编译诊断不一致")
            continue
        require(entry == read(f"check-v{i}"), "候选验证日志不匹配")
        artifact = entry["artifact"]
        if mixed:
            raw = (root / f"lowered-v{i}.txt").read_bytes()
            require(sha(raw) == artifact["lowered"] and
                    verify_mix(raw.decode(), variant["symbol"], design) == artifact["routes"],
                    "MIX 生成代码或直通路径与实测构建不符")
        require(artifact["source"] == variant["sha256"] and
                re.fullmatch("[0-9a-f]{64}", artifact["lowered"]) and
                entry["build"] == signature([meta, artifact]) + f"/v{i}", "构建摘要不符")
        if entry["status"] == "precision_error":
            last = entry["checks"][-1]
            invalid = last["mismatches"] > 0
            if design["kind"] == "softmax":
                validate_row_check(last.get("row_check"), design["rows"], passed=False)
                row = last["row_check"]
                invalid |= not row["passed"] and row["max_row_error"] is not None
            require(last["passed"] is False and invalid, "失败候选没有精度错误记录")
            continue
        group = entry["checks"]
        require(entry["status"] == "pass" and len(group) == 3, "缺少两种输入及图回放验证")
        for index, check in zip((0, 1, 0), group):
            verify(check, index)
        require(group[0] == group[2], "图回放与直接计算结果不同")

    logs = {}

    def measured(label, order, frozen=None):
        record = read(label)
        logs[label] = signature(record)
        require(read(label + ".plan") == dict(groups=order, frozen=frozen) and record["frozen"] == frozen,
                "留出计划或场景改变")
        return record

    result = confirmation(design, settings, meta, entries, measured)
    if "protocol" in cfg or (root / "timing-digests.json").exists():
        require(logs == read("timing-digests"), "原始筛选或确认样本已变化")
    require(result == read("result"), "复算与保留的结论不一致")
    winner = result["version"]
    final = read("final")
    verify(final["last"], 0)
    verify(final["result"], 1)
    last = read(f"confirm-{len(result['rounds']) - 1}")["rows"][-1][0]
    require(final["last"] == entries[str(last)]["checks"][0] and final["version"] == winner
            and final["result"] == entries[str(winner)]["checks"][1], "最终复验发生变化")
    return design, result, pilot, meta, entries


def check_profile(root, design, i, meta, entries):
    launch = read_case(root / f"launch-v{i}.json")
    entry = entries[str(i)]
    require(launch == dict(meta=meta, entry=dict(entry, checks=entry["checks"][:1])),
            "采集构建、输入或精度与计时环境不一致")
    sample = diagnostic(design, root, i)
    require(sample == read_case(root / f"profile-v{i}/diagnosis.json"),
            "采集 CSV 或诊断已变化或 MIX 信号异常")
    return sample


def replay(root):
    cfg, design = frozen_run(root)
    design, result, pilot, meta, entries = _measurements(root, cfg, design)
    for i in {0, pilot, result["version"]}:
        sample = check_profile(root, design, i, meta, entries)
        require(not (design["kind"] in MIXED and sample["issue"]),
                "采集 CSV 或诊断已变化或 MIX 信号异常")
    return design, result


def failed_profile(root, index):
    """Verify the completed prefix of a failed MIX run. Never return a timing verdict."""
    cfg, design = frozen_run(root)
    require(design["kind"] in MIXED and cfg["backend"] == "pto" and cfg["arch"] == 3510
            and cfg["chip"].split("_")[0] == design["target"]["soc"]
            and not (root / "verified.json").exists(), "需要尚未交付的 MIX 实验")
    if (root / "settings.json").exists():
        design, result, pilot, meta, entries = _measurements(root, cfg, design)
        require(index == result["version"] and index not in {0, pilot}, "失败版本与最终待采集版本不符")
        prior, phase = {0, pilot}, "final"
    elif (root / feedback.EXPLORATION).exists():
        initial = diagnostic(design, root, 0)
        design, _, _, _ = feedback.reconstruct(root, design, cfg, diagnostic, exploratory=True)
        pilot, checks = feedback.verify_exploration(root, cfg, design, initial)
        require(index == pilot and index != 0, "失败版本与探索版本不符")
        meta, entries = checks["meta"], checks["entries"]
        prior, phase = {0}, "explore"
    else:
        require(index == 0, "首次采集须为基线")
        launch = read_case(root / "launch-v0.json")
        meta, entries = launch["meta"], {"0": launch["entry"]}
        prior, phase = set(), "baseline"
    for i in prior:
        require(not check_profile(root, design, i, meta, entries)["issue"], "前置采集未通过")
    entry, variant = entries[str(index)], design["variants"][index]
    first = entry["checks"][0]
    require(meta["runtime_soc"] == cfg["chip"] and meta["backend"] == "pto" and meta["arch"] == 3510
            and all(meta[k] == design["target"][k] for k in ("aic", "aiv"))
            and entry["status"] == "pass" and first["passed"] is True and first["guards"] is True
            and first["dataset"]["seed"] == cfg["seed"] and first["checked"] == design["size"]
            and first["mismatches"] == first["nonfinite"] == 0
            and entry["artifact"]["source"] == variant["sha256"] == sha((root / f"v{index}.py").read_bytes())
            and entry["build"] == signature([meta, entry["artifact"]]) + f"/v{index}",
            "失败采集的设备、构建或精度不匹配")
    data = check_profile(root, design, index, meta, entries)
    require(data["issue"] and data["experiment"] is None, "末次采集未复现失败")
    return design, phase, cfg["seed"]
