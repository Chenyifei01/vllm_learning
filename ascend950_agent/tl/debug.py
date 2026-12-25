"""Offline triage for a failed TileLang stage. Never execute or reproduce log text."""

import math
import re


# Check specific failures before their common wrappers. A device fault always
# takes precedence over skipping a compile candidate or collecting more samples.
_RULES = (
    (r"\[assert\]|device(?:[- ]side)? assert|out.of.bounds|guard (?:modified|corrupt)|越界|保护区",
     "DEVICE_ASSERT", "stop", "断言或边界检查失败。",
     "保留首个失败坐标，核对分块起点、尾块掩码和读写范围。",
     "隔离失败进程，在最小出错形状上检查内存访问，排除越界后再计时。"),
    (r"\b507033\b|aclrtsetdevice|device (?:is )?busy|invalid device (?:id|ordinal)|no npu device",
     "DEVICE_SETUP", "check_environment", "设备选择或初始化异常。",
     "核对可见设备映射、健康状态、占用和运行时返回值。",
     "已有启动或采样记录时保留现场，禁止将残缺批次拼入新实验。"),
    (r"out of memory|aclrtmalloc|memory allocation failed|\b(?:hbm|npu) oom\b",
     "DEVICE_MEMORY", "stop", "运行时内存申请失败。",
     "核算输入、输出、工作区和并存候选的内存峰值，检查其他任务占用。",
     "释放本任务不再使用的张量，重新运行相同形状的精度用例。"),
    (r"\b5070\d{2}\b|acl(?:rt|nn).{0,120}fail|pta call acl api failed|npu function error|aicore exception",
     "DEVICE_RUNTIME", "stop", "设备执行或同步失败。",
     "在单候选的启动后立即同步，查找最早的设备异常。",
     "核对跨流水依赖和缓冲区复用顺序，单独验证单缓冲版本。"),
    (r"\b(?:modulenotfounderror|importerror)\b|undefined symbol|cannot open shared object|"
     r"(?:command not found|no such file or directory).{0,100}(?:ptoas|bisheng|msopprof)|"
     r"(?:ptoas|bisheng|msopprof).{0,60}(?:not found|not installed|找不到)",
     "DEPENDENCY", "check_environment", "运行依赖缺失或不兼容。",
     "在实际运行的解释器核对 TileLang、Torch、torch_npu 和共享库路径。",
     "核对 CANN 环境、编译工具和采集程序能否由同一进程找到。"),
    (r"tilelang_default_target|(?:unknown|invalid|unsupported) (?:target|backend)|"
     r"(?:backend|target).{0,50}(?:mismatch|not supported|not available)|后端|架构不符",
     "BACKEND", "check_environment", "编译目标与运行环境可能不匹配。",
     "核对运行时完整 SoC、NpuArch 和启动时选择的后端。",
     "检查实际生成的源码和编译命令，换后端时重新构建。"),
    (r"\b(?:ub(?:uf|_size)?|unified buffer|local\.ub)\b.{0,100}(?:exceed|overflow|too (?:large|small)|limit|insufficient)|"
     r"(?:exceed|overflow|insufficient|too much).{0,100}\b(?:ub|ubuf|unified buffer|local\.ub)\b|UB 超限",
     "UB_CAPACITY", "skip_candidate", "片上缓冲区可能超出可用预算。",
     "核算对齐后的每块输入、输出、临时区及各自的缓冲版本数。",
     "保持输入不变，先减小 tile 或减少一个流水阶段，再编译和复验精度。"),
    (r"t\.pipelined|softwarepipeline|software[_ ]pipeline|annotate_buffer_versions|num_stages|流水依赖",
     "PIPELINE", "skip_candidate", "流水调度或缓冲版本配置异常。",
     "先验证相同分块的串行循环，再逐个恢复流水阶段。",
     "核对每轮读写依赖、迭代次数和每个缓冲区的版本数。"),
    (r"attributeerror|nameerror|unexpected keyword argument|has no attribute|undefined (?:variable|function)",
     "TILELANG_API", "stop", "生成代码使用的符号或参数不可用。",
     "核对实际安装的 TileLang 前端命名空间和函数签名。",
     "用同一解释器编译最小表达式，修正生成模板后重新生成。"),
    (r"ptoas\b|pto assembler|pto assembly",
     "PTO_ASSEMBLY", "skip_candidate", "PTO 汇编阶段出现异常。",
     "保留失败候选的中间表示，核对第一条汇编诊断的指令、向量宽度和操作数类型。",
     "用同一工具链验证缩小后的指令组合。"),
    (r"tvm.{0,100}(?:tir|error)|tirerror|tir\.|prim_func|diagnosticerror|well.?formed",
     "TIR_LOWERING", "skip_candidate", "张量表达式解析或降级失败。",
     "核对输入签名、循环边界、复制范围和索引类型。",
     "先编译单块、单阶段版本，逐步恢复并行和向量化。"),
    (r"nonfinite|non-finite|mismatches?\s*[=:]\s*[1-9]|assert_close|not close|精度|非有限",
     "PRECISION", "skip_candidate", "候选未通过精度验证。",
     "固定输入与容差，检查首个错误坐标、非有限值和未写回位置。",
     "对照高精度参考逐步核对归约轴、广播及类型转换，失败版本不得参与排名。"),
    (r"baseline_drift|clock drift|基线漂移|漂移|区间跨|remeasure",
     "TIMING_DRIFT", "remeasure", "计时漂移或收益区间未收敛。",
     "检查基线首尾区间、预热、频率策略和设备占用。",
     "保留本轮样本，独立重做随机 AB/BA 配对计时。"),
    (r"mix\s*(?:补采|采集)|gm 到 l1 计数异常|aic 出现额外读写|补采记录不连续",
     "MIX_PROFILE", "stop", "MIX 采集未通过一致性检查，暂停调优。",
     "逐次核对内核、每个块的 Cube 和两个 Vector 计数，检查零耗时以及 GM 到 L1 的计划和实测值。",
     "检查 L0C 到 GM 的读写来源。注意力额外配对读写必须由相邻两次采集独立确认。",
     "保留全部异常现场，复核设备状态后另开实验。避免拼接采集或图计时批次。"),
    (r"msopprof|opbasicinfo|pipeutilization|gm 到 ub 计数异常|采集与候选",
     "PROFILE", "remeasure", "采集失败或记录无法与候选绑定。",
     "只采集目标内核的一次启动，核对入口、工作块数和 CSV 明细覆盖。",
     "检查计数与计划搬运量，采集耗时仅用于诊断。"),
)


def diagnose(stage: str, log: str) -> dict:
    """Return fixed guidance for failures. The caller owns all retry decisions."""
    if not isinstance(stage, str) or not isinstance(log, str):
        raise ValueError("阶段和日志必须为字符串")
    # Long compiler traces can repeat generated code. Bound scan time while
    # retaining initial diagnostics and the last exception.
    if len(log) > 262144:
        log = log[:131072] + "\n" + log[-131072:]
    fallback = {"profile": "PROFILE", "msopprof": "PROFILE", "precision": "PRECISION",
                "verify": "PRECISION", "accuracy": "PRECISION"}.get(stage.lower().partition("-")[0])
    result = dict(code="UNKNOWN", action="stop", message="现有日志不足以定位故障。",
                  checks=["保留原始日志，按环境、编译、启动、精度和计时逐阶段定位首个异常。"])
    for pattern, code, action, message, *checks in _RULES:
        if re.search(pattern, log, re.I):
            return dict(code=code, action=action, message=message, checks=checks)
        if code == fallback:
            result = dict(code=code, action=action, message=message, checks=checks)
    return result


def mismatch(actual, expected, atol, rtol, shape) -> dict:
    """Compare flat host buffers in bounded chunks, reporting logical C-order coordinates."""
    import numpy as np

    if not isinstance(shape, (list, tuple)) or not shape or any(
            not isinstance(d, (int, np.integer)) or isinstance(d, bool) or d < 1 for d in shape):
        raise ValueError("需要原输出的正整数形状")
    dims = tuple(map(int, shape))
    size = math.prod(dims)
    for a in (actual, expected):
        if (not isinstance(a, np.ndarray) or a.shape != (size,) or not a.flags.c_contiguous
                or a.dtype not in (np.float16, np.float32, np.float64)):
            raise ValueError("需提供与原形状元素数一致的一维连续浮点数组")
    for tol in (atol, rtol):
        if (not isinstance(tol, (int, float, np.integer, np.floating)) or isinstance(tol, bool)
                or not math.isfinite(tol) or tol < 0):
            raise ValueError("绝对和相对容差必须为非负有限数")
    atol, rtol = float(atol), float(rtol)
    first = None
    mismatches = nonfinite = nonzero_over_zero = 0
    max_abs = max_rel = 0.0
    chunk = 1 << 18
    for start in range(0, size, chunk):
        a = actual[start:start + chunk].astype(np.float64, copy=False)
        e = expected[start:start + chunk].astype(np.float64, copy=False)
        finite = np.isfinite(a) & np.isfinite(e)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            err = np.abs(np.subtract(a, e, out=np.zeros_like(e), where=finite))
            mag = np.abs(e)
            bad = ~finite | ~np.isfinite(err) | (err > atol + rtol * mag)
            rel = np.divide(err, mag, out=np.zeros_like(e), where=finite & (mag > 0))
        max_abs = max(max_abs, float(err.max()))
        max_rel = max(max_rel, float(rel.max()))
        nonfinite += int(np.count_nonzero(~finite))
        nonzero_over_zero += int(np.count_nonzero(finite & (mag == 0) & (a != 0)))
        mismatches += int(np.count_nonzero(bad))
        if first is None and bad.any():
            first = list(map(int, np.unravel_index(start + int(bad.argmax()), dims)))
    return dict(passed=mismatches == 0, checked=size, mismatches=mismatches, nonfinite=nonfinite,
                first=first, nonzero_over_zero=nonzero_over_zero, atol=atol, rtol=rtol,
                max_abs=max_abs if nonfinite < size and math.isfinite(max_abs) else None,
                max_rel=max_rel if nonfinite < size and not nonzero_over_zero and math.isfinite(max_rel) else None)
