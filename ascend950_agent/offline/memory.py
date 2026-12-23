"""Local experiment notes. Retrieval never supplies timings or acceptance evidence."""

import hashlib
import json
from pathlib import Path

from ..evaluator import DIRECTIONS, MODES, require, valid_text
from ..judge import read_case, run


FAMILIES = ("elementwise", "reduction", "softmax", "matmul", "mixed")
_KEYS = ("operator", "soc", "dtype", "layout", "mode", "shape", "family")
_DECISIONS = ("BETTER", "BELOW_TARGET")
_SCOPES = {
    "exact": "查询字段相同。仍要确认输入、设备、频率和构建，在当前场景独立复验。",
    "same_operator": "同算子但形状不同或缺少匹配的完整签名。重新核算广播、负载和尾块。",
    "family": "同类算子的弱提示。先核对依赖与读写模式，再独立复验。",
}


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def signature(tensors):
    """Fingerprint all I/O shapes in order. Ignore variable names and planned passes."""
    if not tensors:
        return None
    return _digest([[t["io"], t["shape"], t["dtype"]] for t in tensors])


def _key(context):
    require(all(valid_text(context.get(k)) for k in _KEYS), "缺少算子、SKU、精度、布局、模式、形状或类别")
    require(context["soc"] in ("Ascend950DT", "Ascend950PR") and context["mode"] in MODES,
            "检查经验的 SKU 和执行模式")
    require(context["family"] in FAMILIES, "未知的算子类别")
    return {k: context[k] for k in _KEYS}


def _load(path):
    entry = read_case(path)
    require(isinstance(entry, dict), "经验文件格式错误")
    checksum = entry.pop("checksum", None)
    require(entry.get("schema") == "ascend950.experiment.v1" and checksum == _digest(entry)
            and path.name == f"trial-{entry.get('id')}.json", f"经验记录校验失败 {path.name}")
    return entry


def remember(directory: Path, case: dict, *, build: str, change: str,
             hypothesis: str, family: str) -> dict:
    """Rejudge the entire raw case before extracting one confirmed contrast."""
    require(all(valid_text(v) for v in (build, change, hypothesis)), "请指定候选构建、具体改动和机制假设")
    require(isinstance(case, dict) and case.get("origin") == "board", "经验只接受原始实板用例")
    try:
        report = run([case], [])
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("原始实板用例不完整") from exc
    result = report["cases"][0]
    require(not result["evidence_gaps"] and not result["baseline_drift"]
            and result["bound_status"] in ("NO_BOUND", "NEAR_BOUND", "GAP_UNRESOLVED")
            and case.get("search", {}).get("paired_holdout") is True,
            "实板证据有缺口、模型冲突、基线漂移或缺少独立配对确认")
    context = result["context"]
    require(context["device"].strip().lower() not in ("demo", "simulated", "simulator"),
            "不能记录模拟设备的结果")
    trial = next((t for t in result["trials"] if t["build"] == build), None)
    require(trial is not None and trial["direction"] in DIRECTIONS and trial["decision"] in _DECISIONS,
            "候选缺失、精度错误、属于组合对照或收益未决")
    raw = next(t for t in case["search"]["trials"] if t["build"] == build)
    # Deduplicate by the actual comparison, not by its free-text description.
    key = _digest([result["context_id"], build, raw["pairs_us"]])
    entry = dict(_key(dict(context, family=family)), schema="ascend950.experiment.v1",
                 id=key, context_id=result["context_id"], case_digest=_digest(case),
                 signature=signature(case.get("tensors")),
                 build_digest=_digest(build), direction=trial["direction"], decision=trial["decision"],
                 gain=trial["gain"], policy=report["policy"], change=change.strip(),
                 hypothesis=hypothesis.strip())
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"trial-{key}.json"
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(dict(entry, checksum=_digest(entry)), stream,
                      ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
    except FileExistsError:
        require(_load(path) == entry, "同一配对已有不同注释或证据，不能重复计入或覆盖")
    return entry


def recall(directory: Path, query: dict, limit=5) -> list[dict]:
    """Rank descriptions by fit. Even an exact shape match needs fresh validation."""
    require(type(limit) is int and limit >= 0, "经验数量须为非负整数")
    target = _key(query)
    buckets = {scope: [] for scope in _SCOPES}
    for path in sorted(Path(directory).glob("trial-*.json")):
        note = _load(path)
        source = _key(note)
        if any(source[k] != target[k] for k in ("soc", "dtype", "layout", "mode", "family")):
            continue
        if source["operator"] != target["operator"]:
            scope = "family"
        else:
            exact = source["shape"] == target["shape"] and note.get("signature") == query.get("signature")
            scope = "exact" if exact else "same_operator"
        info = {k: note[k] for k in ("id", "direction", "change", "hypothesis", "decision")}
        buckets[scope].append(dict(source, **info, scope=scope, note=_SCOPES[scope],
                                   requires_revalidation=True))
    return [item for group in buckets.values() for item in group][:limit]
