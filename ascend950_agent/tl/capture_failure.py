"""Summarize an exhausted MIX retry chain offline, without selecting a kernel."""

import re

from ..evaluator import require
from ..judge import read_case
from .debug import diagnose
from .pipeline import failed_captures
from .plan import signature
from .replay import failed_profile


def _attempt(number, data):
    issue, metrics = data["issue"], data["metrics"]
    require(issue and data["experiment"] is None, "失败链中存在可用采集")
    row = dict(attempt=number, gm_to_l1_kb=metrics.get("gm_to_l1_kb"))
    pipe = re.search(r"\b(aic|aiv)(?:_(?:cube|mte2|fixpipe|vec|mte3))?_time\(us\) 存在零耗时", issue)
    if issue.startswith("AIC 出现额外读写"):
        row.update(reason="UNCONFIRMED_PAIR", blocks=metrics["residual_blocks"],
                   bytes_per_block=metrics.get("residual_bytes_per_block", 128))
    elif pipe:
        row.update(reason="ZERO_TIME", field=pipe.group().split()[0])
    elif "GM 到 L1" in issue:
        row.update(reason="GM_TO_L1")
    elif "L0C 到 GM" in issue:
        row.update(reason="L0C_TO_GM")
    else:
        row.update(reason="INVALID_COUNTERS")
    return row


def explain(root):
    manifest = root / "failure.json"
    failure = read_case(manifest) if manifest.exists() else None
    if failure is not None:
        require(failure.get("code") == "MIX_PROFILE" and failure.get("action") == "stop",
                "目录诊断需要 MIX 采集耗尽后的失败记录。其他异常请传入日志文件")
    nested = failure is None or "stage" not in failure
    if nested:
        seeds = [p.parent for parent in (root, root / "follow-up") for p in parent.glob("seed-*/failure.json")
                 if re.fullmatch(r"seed-[0-9]+", p.parent.name)]
        require(len(seeds) == 1, "请指定单个失败种子的实验目录")
        root = seeds[0]
        failure = read_case(root / "failure.json")
    label = failure.get("stage", "")
    require(re.fullmatch(r"profile-v(0|[1-9][0-9]*)", label)
            and failure.get("code") == "MIX_PROFILE" and failure.get("action") == "stop",
            "缺少 MIX 采集失败阶段")
    index = int(label.removeprefix("profile-v"))
    design, phase, seed = failed_profile(root, index)
    require(not nested or root.name == f"seed-{seed}", "失败目录与输入种子不符")
    data = failed_captures(root, design, index)
    require(failure.get("attempts") == [dict(record=path, digest=signature(item)) for path, item in data.items()],
            "采集顺序或诊断摘要与失败清单不符")
    attempts = [_attempt(n, item) for n, item in enumerate(data.values(), 1)]
    info = diagnose(label, "MIX 采集")
    if any(a["reason"] in {"ZERO_TIME", "GM_TO_L1"} for a in attempts):
        info["checks"].insert(0, "核对设备状态和同卡采集是否重叠。零耗时或搬运量异常时不能判断瓶颈。")
    return dict(info, diagnostic_only=True, phase=phase, stage=label, seed=seed,
                planned_gm_to_l1_kib=design["variants"][index]["gm_to_l1_bytes"] / 1024,
                attempts=attempts)
