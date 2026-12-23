"""Adapters for explicitly requested local CANNBot tools. No network or device discovery."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from ..evaluator import require


DESIGN = "ops-design-paradigms/references/paradigms/common/scripts/design_evidence.py"
PROFILE = "ops-profiling-report/tools/tool-msopprof/scripts/msopprof_tools.py"


def skills_dir():
    return Path.home() / ".cannbot" / "codex-workbench" / ".agents" / "skills"


def inventory(root):
    """Describe local files only. A found role has not been dispatched."""
    names = ("ops-design-paradigms", "ascendc-tiling-design", "ops-perf-analysis",
             "ops-profiling-report", "ascendc-performance-review")
    return dict(skills={n: (root / n / "SKILL.md").is_file() for n in names},
                tools={k: (root / v).is_file() for k, v in (("design_evidence", DESIGN), ("inspect", PROFILE))},
                local_roles={n: (Path.home() / ".codex" / "agents" / (n + ".toml")).is_file()
                             for n in ("perf-optimize", "tilelang-perf-analysis-expert")},
                dispatched=False)


def _run(script, *args, data=None, codes=(0,)):
    require(script.is_file(), f"找不到指定的 CANNBot 工具 {script.name}，请核对 --skills-dir")
    # These trusted scripts import sibling modules. Ignore PYTHON* and user site.
    p = subprocess.run([sys.executable, "-B", "-E", "-s", "-X", "utf8", str(script.resolve()), *args],
                       text=True, encoding="utf-8", capture_output=True, input=data, timeout=60,
                       cwd=script.resolve().parent)
    require(p.returncode in codes, f"{script.name} 失败 ({p.returncode}) {p.stderr[-320:]}")
    return p.stdout.strip(), p.returncode


def audit(root, request):
    script = root / DESIGN
    block, status = _run(script, data=json.dumps(request, allow_nan=False), codes=(0, 1, 3))
    lines = block.splitlines()
    require(len(lines) >= 3 and lines[0] == "\x60\x60\x60regbase-evidence" and lines[-1] == "\x60" * 3,
            "无法识别 CANNBot 缓冲区证据格式")
    evidence = json.loads("\n".join(lines[1:-1]))
    require(evidence["input"] == request, "CANNBot 返回了其他计算图的证据")
    with tempfile.TemporaryDirectory() as tmp:
        doc = Path(tmp).resolve() / "evidence.md"
        doc.write_text(block + "\n", encoding="utf-8")
        check, _ = _run(script, "--verify", str(doc), codes=(status,))
    expected = {0: "passed", 1: "failed", 3: "needs_review"}[status]
    summary = json.loads(check)
    require(summary["cases"] == [request["case"]] and summary["statuses"] == [expected]
            and evidence["result"]["status"] == expected, "CANNBot 复核结果不一致")
    return evidence


def crosscheck(root, directory, basic):
    """Cross-check a single launch. Never elevate Task Duration into a judge sample."""
    raw, _ = _run(root / PROFILE, "inspect", str(directory.resolve()), "--brief")
    result = json.loads(raw)
    require(result["provider"] == "msopprof" and result["status"] == "parsed"
            and result["launches"] == 1 and len(result["kernels"]) == 1, "需要唯一的 msOpProf 记录")
    kernel = result["kernels"][0]
    duration = float(kernel["duration_us"])
    require(kernel["name"] == basic["op_name"] and
            math.isclose(duration, basic["task_duration_us"], rel_tol=1e-6, abs_tol=1e-6),
            "CANNBot 与本地解析的任务名或耗时不一致，暂停比较")
    return dict(kernel=kernel["name"], duration_us=duration, diagnostic_only=True, matched=True)
