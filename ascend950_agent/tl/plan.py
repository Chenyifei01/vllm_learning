"""Rebuild every candidate from static tensors and a restricted Golden graph."""
import hashlib
import json
from pathlib import Path

from ..evaluator import require
from ..judge import read_case
from ..offline.agent import prepare, sha
from . import attention, attention_contract, cv, cv_contract, point, rms, softmax, softmax_contract

ATOL, RTOL = 2e-6, 1e-5
ATTENTION_ATOL, ATTENTION_RTOL = 5e-4, 2e-3
MIXED = {"matmul_relu", "attention"}


def tolerances(design):
    if design["kind"] == "attention":
        return ATTENTION_ATOL, ATTENTION_RTOL
    return (0, 0) if design["kind"] == "matmul_relu" else (ATOL, RTOL)


def signature(value):
    return sha(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def _seal(kind, variants):
    prefix = {"rmsnorm": "tl_rms_v", "softmax": "tl_softmax_v", "pointwise": "tl_fused_v",
              "matmul_relu": "tl_cv_v", "attention": "tl_attention_v"}[kind]
    for v in variants:
        v["symbol"] = prefix + str(v["id"])
        v["sha256"] = sha(v["source"].encode())
        compile(v["source"], "candidate.py", "exec")


def make(source, spec, *, legacy_attention=False):
    experiment = None
    if isinstance(spec, dict) and "experiment" in spec:
        spec = spec.copy()
        experiment = spec.pop("experiment")
        require(experiment == "attention_alpha", "未知的 TileLang 后续实验")
    plan = prepare(source, spec)
    design = (rms.design(plan, include_simd=True) or softmax.design(plan) or cv.design(plan)
              or attention.design(plan, legacy=legacy_attention) or point.design(plan))
    design.update(query=plan["query"], scenario=plan["scenario_id"], golden=plan["source_sha256"],
                  tensors=plan["graph"]["tensors"], target=plan["spec"]["target"])
    if experiment:
        require(design["kind"] == "attention", "行修正系数实验仅适用于 FlashAttention")
        design["experiment"] = experiment
        for v in design["variants"]:
            v["alpha_fused"] = False
    _seal(design["kind"], design["variants"])
    return design


def expand(design, profile, winner=None):
    """Preserve initial IDs. Rebuild the new sources from the same CSV on replay."""
    if design["kind"] == "matmul_relu":
        extra = cv.refine(design, profile, winner)
    elif design["kind"] == "attention":
        extra = attention.refine(design, profile, winner)
    elif design["kind"] == "softmax":
        extra = (softmax.refine(design, profile) if winner is None
                 else softmax.follow_up(design, profile, winner))
    else:
        return design, None
    _seal(design["kind"], extra)
    hint = profile.get("experiment") or {}
    expanded = dict(design, variants=design["variants"] + extra)
    evidence = dict(baseline=signature(design), profile=signature(profile), plan=signature(expanded),
                    direction=hint.get("direction"), basis=hint.get("basis"), value=hint.get("value"),
                    added=[{k: val for k, val in v.items() if k != "source"} for v in extra])
    if winner is not None:
        evidence["winner"] = winner
    return expanded, evidence


def load(source, spec):
    return make(Path(source).read_text(encoding="utf-8-sig"), read_case(Path(spec)))


def frozen_plan(root, digest):
    """Recreate a legacy uniform plan only when its original digest matches."""
    source = (root / "golden.txt").read_text(encoding="utf-8-sig")
    spec = read_case(root / "spec.json")
    design = make(source, spec)
    if design.get("query_schedule") and signature(design) != digest:
        design = make(source, spec, legacy_attention=True)
    require(signature(design) == digest, "Golden、规格或设计不一致")
    return design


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
    unit = "元素" if design["kind"] == "pointwise" else "行"
    mixed = design["kind"] in MIXED
    if design["kind"] == "attention":
        lines[2] = (f"FP16 Q/K/V → FP32 · M={design['m']} N={design['n']} D=128 · "
                    f"{design['target']['soc']} · {design['target']['aic']} AIC / {design['target']['aiv']} AIV")
        lines[4:6] = ["每组处理 128 行查询，两个 AIV 各维护 64 行的最大值、分母与输出。逐块读入 K 和 V。",
                      "QK 和 PV 两次从 L0C 直送 UB，未归一化的权重从 UB 直送 L1。表内为每个 AIV 的 UB 数据预算。",
                      "流水级数为编译请求。运行时核对 PTO、MIX 采集、精度与独立计时。"]
        if design.get("experiment") == "attention_alpha":
            lines.insert(7, "第二轮反馈将追加行修正系数的融合指数差对照，原始对照仍全部保留。")
        if design.get("query_schedule"):
            s = design["query_schedule"]
            q, tail = divmod(s["tiles"], s["blocks"])
            lines.insert(7, f"{s['tiles']} 个查询块由 {s['blocks']} 个逻辑块分担，每块处理 {q} 轮，"
                         f"编号最高的 {tail} 个块各多处理一轮。原等分方案为 {s['uniform_blocks']} 块，"
                         f"每块 {s['tiles'] // s['uniform_blocks']} 轮。两种方案保留同算法配对对照。")
    elif mixed:
        lines[2] = (f"FP16 × FP16 → FP32 · M={design['m']} K={design['k']} N={design['n']} · "
                    f"{design['target']['soc']} · {design['target']['aic']} AIC / {design['target']['aiv']} AIV")
        lines[4:6] = ["左输入经 UB 做 ReLU 后送至 L1。" if design["pre_relu"] else "输入直接读入 L1。",
                      "L0C 经 FixPipe 分两路送至 UB，两个 AIV 各处理半块并写回。表内预算按每个 AIV 的 UB 计算。",
                      "源码仅表示设计意图。运行时另查 PTO 生成代码与 MIX 采集。"]
        unit = ""
    for v in design["variants"]:
        filename = f"v{v['id']}.py"
        (root / filename).write_bytes(v["source"].encode())
        span = f"{v['tile']} × {v['width']}" if mixed else f"{v['tile']} {unit}"
        lines.append(f"|[{filename}]({filename})|{v['mode']}|{v['blocks']}|{span}|"
                     f"{v['stages']}|{v['ub_bytes']}|")
    (root / "design.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def dataset(design, seed):
    import numpy as np
    oracle = {"rmsnorm": rms.oracle, "pointwise": point.oracle, "softmax": softmax_contract.oracle,
              "matmul_relu": cv_contract.oracle, "attention": attention_contract.oracle}[design["kind"]]
    inputs, expected = oracle(design, seed)
    require([x.size for x in inputs] == design["inputs"] and expected.size == design["size"]
            and np.isfinite(expected).all(), "Golden 输出或输入长度错误")
    h = hashlib.sha256()
    for a in inputs:
        h.update(a)
    return inputs, expected, dict(seed=seed, inputs=h.hexdigest(), reference=sha(expected))
