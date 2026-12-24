"""Rebuild every candidate from static tensors and a restricted Golden graph."""
import hashlib
import json
from pathlib import Path

from ..evaluator import require
from ..judge import read_case
from ..offline.agent import prepare, sha
from . import point, rms

ATOL, RTOL = 2e-6, 1e-5


def signature(value):
    return sha(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def make(source, spec):
    plan = prepare(source, spec)
    design = rms.design(plan, include_simd=True) or point.design(plan)
    design.update(query=plan["query"], scenario=plan["scenario_id"], golden=plan["source_sha256"],
                  tensors=plan["graph"]["tensors"], target=plan["spec"]["target"])
    for v in design["variants"]:
        v["symbol"] = ("tl_rms_v" if design["kind"] == "rmsnorm" else "tl_fused_v") + str(v["id"])
        v["sha256"] = sha(v["source"].encode())
        compile(v["source"], "candidate.py", "exec")
    return design


def load(source, spec):
    return make(Path(source).read_text(encoding="utf-8-sig"), read_case(Path(spec)))


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def write(root, design):
    root.mkdir(parents=True, exist_ok=False)
    save(root / "plan.json", design)
    lines = [f"# {design['query']['operator']} · TileLang Ascend", "",
             f"FP32 · {design['query']['shape']} · {design['target']['soc']} · {design['target']['aiv']} AIV",
             "", "每个候选使用相同的扁平连续输入，最后一个参数为预分配的输出。逻辑块可多于物理核。",
             "数据缓冲预算不包含编译器临时空间。只有完成设备验证的版本可参与计时。", "",
             "|版本|模式|逻辑块|每块每次处理量|流水级数|数据缓冲 B|", "|---|---|---:|---:|---:|---:|"]
    unit = "行" if design["kind"] == "rmsnorm" else "元素"
    for v in design["variants"]:
        filename = f"v{v['id']}.py"
        (root / filename).write_bytes(v["source"].encode())
        lines.append(f"|[{filename}]({filename})|{v['mode']}|{v['blocks']}|{v['tile']} {unit}|"
                     f"{v['stages']}|{v['ub_bytes']}|")
    (root / "design.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def dataset(design, seed):
    import numpy as np
    oracle = rms.oracle if design["kind"] == "rmsnorm" else point.oracle
    inputs, expected = oracle(design, seed)
    require([x.size for x in inputs] == design["inputs"] and expected.size == design["size"]
            and np.isfinite(expected).all(), "Golden 输出或输入长度错误")
    h = hashlib.sha256()
    for a in inputs:
        h.update(a)
    return inputs, expected, dict(seed=seed, inputs=h.hexdigest(), reference=sha(expected))
