"""Keep adaptive exploration separate from the independent confirmation."""

from ..evaluator import require
from ..judge import read_case
from .debug import diagnose
from .plan import expand, signature
from .policy import queue, screen

PROTOCOL = "tl950-v2"
KINDS = {"softmax", "matmul_relu"}
EXPLORATION = "explore/settings.json"


def settings(config, design, initial):
    return dict(config, plan=signature(design), order=queue(design["variants"], initial))


def explore(settings, entries, read):
    valid = [i for i in settings["order"] if entries[str(i)]["status"] == "pass"]
    winner, steps = screen(valid, read, settings["seed"] + 10000)
    return dict(version=winner, screen=steps)


def verify_exploration(root, cfg, design, initial):
    """Reconstruct every exploratory pair before using its winner for codegen."""
    folder = root / "explore"

    def read(name):
        return read_case(folder / (name + ".json"))

    planned = settings(cfg, design, initial)
    require(read("settings") == planned, "探索参数或顺序不符")
    checks = read("checks")
    entries = checks["entries"]
    require(set(entries) == set(map(str, planned["order"])), "探索验证记录不完整")
    for i in planned["order"]:
        entry = entries[str(i)]
        if entry["status"] == "compile_error":
            log = (folder / f"compile-v{i}.log").read_text(encoding="utf-8")
            require(diagnose("compile", log) == entry["diagnosis"] and
                    entry["diagnosis"]["action"] == "skip_candidate", "探索编译诊断不一致")
        else:
            require(entry == read(f"check-v{i}"), "探索验证日志不匹配")
    logs = {}

    def measured(label, order):
        record = read(label)
        require(read(label + ".plan") == dict(groups=order, frozen=None) and record["frozen"] is None,
                "探索配对计划不符")
        logs[label] = signature(record)
        return record

    outcome = explore(planned, entries, measured)
    require(logs == read("timing-digests") and read("result") == outcome, "探索计时或保留版本不符")
    return outcome["version"], checks


def reconstruct(root, design, cfg, diagnostic, *, exploratory=False):
    """Recreate either stage from the original Golden and profiler tables."""
    initial = diagnostic(design, root, 0)
    design, evidence = expand(design, initial)
    if evidence is not None:
        require(evidence == read_case(root / "refinement.json"), "追加候选与基线采集不符")
    winner, checks = 0, None
    if cfg.get("protocol") == PROTOCOL and not exploratory:
        winner, checks = verify_exploration(root, cfg, design, initial)
        data = diagnostic(design, root, winner) if winner else initial
        design, evidence = expand(design, data, winner)
        require(evidence == read_case(root / "feedback.json"), "二次扩展与探索版本采集不符")
    return design, settings(cfg, design, initial), winner, checks
