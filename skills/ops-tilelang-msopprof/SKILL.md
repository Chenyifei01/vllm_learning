---
name: ops-tilelang-msopprof
description: 在 Ascend 950 上用 msopprof 进行算子性能验收、PR 计时证据复核、PyTorch 或 AscendC 对照、设备任务时延、有效带宽与流水计数器分析。适用于正式报数、检查新提交能否沿用旧性能数据和多任务对照。原始 trace.json 采集另用 ops-tilelang-pipeline-trace。
---

# Ascend 算子设备性能验收

以 `msopprof` 的独立设备任务测量作为算子性能验收依据。主机计时、事件计时、框架 benchmark、仿真和 PipeTimeline 可用于调优或各自的仓内验证，分别列明口径。用户要求审核已有数据时优先离线复核。没有有效的设备测量时，说明尚未验证。

## 定义比较

- 固定代码版本、实际导入路径、后端、设备及额定频率、软件版本、核数配置、输入格式、对齐与偏移。先验证精度、输入只读性或原地语义，确保对照完成同样的工作。记录是否预分配、是否融合及是否复用缓存。
- 默认选择 4–6 个有区分度的 benchmark 形状，覆盖生产热点、调度分界和主要瓶颈。正确性用例另计。各实现同种子、同顺序、同输入轮换策略、分进程。优先独占卡，易波动的优化跨批交替复测。
- 记录真实发射顺序和任务数。基线可用已验证的 PyTorch NPU、AscendC 等实现。检查不必要的重复计算，不能混用不同版本的基线。无法运行的对照只报告已有证据。
- 重测时先比较源提交与当前版本的算子、kernel、配置、工具链和形状。仅测试、文档变动可以保留标明采集 SHA 的旧数据。任何未经新测的数据均须标为历史结果，不能将旧表改成新提交实测。

## 采集

先加载 CANN 和目标 Python 环境，确认 `msopprof --help`。一次采集只测一种实现。常用起点为预热 5 次、每形状 20 组独立输入。输入轮换不能证明 HBM 冷缓存。用 CPU 准备输入和参考值，预先完成设备搬入，同步后再运行连续调用，保留所有输出并在结束后同步核对。原地算子应检查回放是否会重复改变输入，必要时改用匹配的测量方法。

下方只适用于支持内核回放、固定串行任务链的驱动。每组调用前输出 `print("Capture", mode, *shape, flush=True)`，逐次验算全部通过后输出 `print("Verified", mode, *shape, rounds, flush=True)`。合并保存 stdout 和 stderr。任务数量按各组的调用次数乘实际任务数后求和。先确认未夹入初始化、随机数、参考计算等设备任务。

```bash
(
    set -eu
    work=$(mktemp -d)
    printf '采集目录 %s\n' "$work"
    export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
    TASK_QUEUE_ENABLE=0 msopprof --aic-metrics="${METRICS:-BasicInfo}" --warm-up=5 \
        --launch-count="${LAUNCH_COUNT:?}" --replay-mode=kernel --output="$work/profile" \
        python -Bu "${PROFILE_DRIVER:?}" "${MODE:?}" >"$work/capture.log" 2>&1
    grep -E 'Capture |Verified |WARN|ERROR' "$work/capture.log"
)
```

`BasicInfo` 采任务时延，`PipeUtilization` 可同时获取各核流水计数器，实际选择与输出要以安装版本为准。确认本次没有采集失败或漏采。只读脚本不会发射设备任务。

## 核对原始记录

将 `RUN` 指向上述采集目录。下面是单任务 FP4 的示例，参数按实际采集修改。

```bash
stats="${OPS_TILELANG_SKILLS_DIR:-${CODEX_HOME:-$HOME/.codex}/skills}/ops-tilelang-msopprof/scripts/task_times.py"
python3 "$stats" "$RUN/profile" --log "$RUN/capture.log" --mode pack \
    --shapes 256x1024 1024x1024 1024x1536 8192x8192 --rounds 20 \
    --tasks 1 --kernels quant_fp4_pack_kernel --bytes 393216 1572864 2359296 100663296
```

- 输入为一份 `OPPROF_*` 目录或其父目录及完整日志，支持 `[device*/]核名/数字编号/OpBasicInfo*.csv`。脚本按启动日志和从 0 连续的全局或逐核名编号对齐。核实 PID、设备、核名、块数、次数、时长与频率。不同的日志或文件布局应按实际格式重新建立映射，不能猜顺序。缺记录、错位或无有效任务时停止报数。
- PyTorch 如实测为六个串行任务，单独采集后可用 `--tasks 6 --kernels 'StridedSlice_*' 'BitwiseAnd_*' 'StridedSlice_*' 'BitwiseAnd_*' 'Mul_*' 'BitwiseOr_*'`。必须以本次日志为依据，不能沿用固定任务数。跨流或任务重叠时禁止把相加的耗时当成调用时延。
- 当前频率偏离额定值时，脚本默认暂停输出便于核查，可用 `--allow-off-rated` 保留全样本做诊断。该策略用于核对采集条件。报告频率分布和离群值，必要时同条件重采，禁止只删慢点。脚本退出 0 也不能替代 Golden 和采集设置审查。

## 报告口径

- 使用 `OpBasicInfo*.csv` 中的 `Task Duration(us)`。固定串行对照先按一次调用合计所有任务，再对各次调用取中位数。给出调用数、任务数、离散程度、异常说明和原始记录索引。设备任务耗时不包含 Python 调度、分配和任务间等待。
- 时延缩短率为 `1 - 新时延 / 基线时延`，加速比为两组时延中位数之比。有效带宽 TB/s 为 `逻辑读写字节数 / (时延微秒 × 10^6)`。列出字节公式、读写和工作区假设。峰值及目标占比仅按已核实机型、数据类型和瓶颈计算，不套用其他机型峰值。
- 对 `PipeUtilization` 的有效逐核行检查 block/sub-block 标识、有效周期、记录完整性，排除汇总行。AIV 和 AIC 分开。每次任务的单条流水占比按 `Σ(核周期 × 核占比) / Σ核周期` 计算，再跨轮取中位数。不可将可并行的流水占比相加，也不能把忙时解释为实际 HBM 流量。全零或缺失计数器标明不可用。
- 将原始日志、完整样本和运行环境保留在本地。写入 PR 或资料仓前单独确认授权与公开范围。配图按 [流水技能](../ops-tilelang-pipeline-trace/SKILL.md) 处理。仓库规定的基线、显存画像与其他验证根据任务范围单独报告。
