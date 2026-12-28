---
name: ops-tilelang-pipeline-trace
description: 在 Ascend 950 上采集、挑选和复核 msopprof PipeTimeline 的原始 trace.json。适用于最佳流水图、MTE2/VECTOR/MTE3 重叠、流水空泡、混合核、对比或 PR 图注。设备时延与带宽单独使用 ops-tilelang-msopprof。
---

# 从实机采集到最终 trace.json

目标是让读者能从同一份原始事件复核优化结论。先选正确且经独立测量表现好的实现，再选能代表这个实现的完整样本。不要按重叠率、最短跨度或图面是否紧凑挑冠军。用户只要求读图或校验时，直接做离线分析。

## 确认要采的任务

- 核实算子公开入口、源提交及未提交差异、实际导入路径、设备型号、CANN、TileLang、PyTorch、后端、输入形状与 dtype、布局、调度和核数。优先选真实工作负载中能进入稳态流水的形状。短输入或尾块有不同路径时单独说明。
- 先跑独立 Golden 并验证当前版本。先在 CPU 准备输入和参考值，搬到调用方选好的设备后同步。避免随机数、初始化、拷贝转换或参考实现抢占目标发射序号。驱动经公开接口调用，保留输出并同步，逐项比对，按接口检查只读输入或原地更新。失败退出非零，通过后打印 `Verified` 和形状。
- 调用前用 `print("Capture", mode, tuple(x.shape), backend, flush=True)` 记录实际方向、输入形状和后端。验证日志区分输入与输出形状。核实每次调用发射的设备任务数。多内核、同名不同方向、可变分支要按日志顺序逐个映射，不能凭目录编号猜任务。必要时单方向、单形状、独立进程采集。原地更新或跨调用有状态时先核实回放方式和状态恢复。
- 使用空闲设备和仓外新目录，避免同时跑其他采集。先检查本机 `msopprof --help`。只在已要求实机采集的任务中启动下列命令。

## 采集

在已加载 CANN 和 Python 环境的算子仓根目录执行。将 `PROFILE_DRIVER` 设为已核验的驱动绝对路径，`LAUNCH_COUNT` 设为要采的实际设备任务数。命令适用于支持 kernel replay 的路径。验证日志保存在本机。已有完整的 FP4 驱动示例见 [algorithm.md 的复现段](https://github.com/Chenyifei01/vllm_learning/blob/d3b59ea7d95cae44c01de1ca869a0af42a67d0c8/quant_fp4_pack/algorithm.md#L277)。

```bash
(
    set -eu
    run=$(mktemp -d)
    printf '采集目录 %s\n' "$run"
    export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
    TASK_QUEUE_ENABLE=0 msopprof --aic-metrics=PipeTimeline --warm-up=5 \
        --launch-count="${LAUNCH_COUNT:?}" --replay-mode=kernel --output="$run/profile" \
        python -Bu "${PROFILE_DRIVER:?}" >"$run/capture.log" 2>&1
    grep -E 'Capture |Start profiling on device|Warm Up|Verified|Start analyze kernel|Task Duration|WARN|ERROR' "$run/capture.log"
    find "$run/profile" -type f \( -name trace.json -o -name 'OpBasicInfo*.csv' \)
)
```

逐项确认退出码、日志中的 `Capture` 与 `Verified`、实际 kernel 序列、回放和采集告警。单任务文件可能直接放在 `OPPROF_*`，多任务可能在设备、核名、序号子目录。用日志中的 PID、设备、任务序号、核名、Task Duration 将 `OpBasicInfo*.csv` 和 trace 对齐。子块采样丢失警告即使伴随成功日志也要复查并披露。

## 离线核验与选样

将 `KERNEL` 设为预期的完整 Op Name，`TRACE` 指向某个候选。脚本只读取文件，每份候选输出一行 JSON，原始文件不变。

```bash
inspect="${OPS_TILELANG_SKILLS_DIR:-${CODEX_HOME:-$HOME/.codex}/skills}/ops-tilelang-pipeline-trace/scripts/inspect_trace.py"
python3 "$inspect" --kernel "$KERNEL" "$TRACE"
```

- 可传多个候选，分别判读。已知调度时传 `--blocks` 核对 Block Dim，已知**采样**核数时传 `--aiv`、`--aic`。调度核数与采样核数分开记录。防止仅余一个完整核的残片被误选。
- `candidate` 仅表示文件级检查通过。还需核对采集日志、输入输出、版本、方向、形状和重复样本。退出码 0 表示全部为候选。1 表示有 `review` 待核验，2 表示有 `invalid`。仅存 JSON 的历史样本可分析，缺原始 CSV 时用已知 SHA-256 和归档记录核实，不能冒充新采集。
- 校验每个采样核的活动跨度、必需轨道、核间离散程度和同次 Task Duration。脚本在最长可见跨度与同次任务时长之比小于 0.80 或大于 1.05，或某核跨度不足同类最长跨度 80% 时提示复核。这些经验值用于定位问题，需结合负载分布、尾块和重复采样判断。多阶段、天然无某条流水、SIMT/Warp 或不支持的格式需要按架构复核，不补画缺失区间。
- 可比较的多次采集中，先排除身份或正确性不明、缺轨、明显截断和不稳定的样本。优先选有完整旁证、跨度和轨道活动与同配置重复采集中位水平吻合的一份。若均有问题，说明缺口，在授权范围内针对性复采。保留异常记录，禁止拼接不同次运行或裁掉空泡。

## 读图和交付

- 以 `pid` 区分核、`tid` 区分流水，按同核 `ph=X` 的原始 `ts`、`dur` 读微秒。此格式的 `displayTimeUnit=ns` 仅影响查看器显示。排除 MarkStamp 等标记。区间可能已合并，不等同于指令或 tile 数。
- 先按核合并重叠区间。AIV 的计算搬运重叠率为各核 `VECTOR ∩ (MTE2 ∪ MTE3)` 的时长之和除以各核 VECTOR 忙时之和。AIC 单列 `CUBE ∩ (MTE1 ∪ MTE2 ∪ FIXP)` 相对 CUBE 的比值。不要混合两种分母。最长可见空隙只表示被观测轨道同时空闲，不能直接认定为依赖阻塞。
- 各类核分别选择首尾跨度最接近中位数的核，等距按核名。展示全程与同核局部窗口。AIV 可用 `representative_longest_three_way_us` 定位搬入、计算、写回同时活跃的窗口。用独立的 [$ops-tilelang-msopprof](../ops-tilelang-msopprof/SKILL.md) 数据判断收益，不能用流水跨度或跨核忙时作为端到端时延。
- 交付保留所有已采样核的原始 `trace.json`。只复制已核准的一份，复制后用 `cmp` 和 `sha256sum` 复核。查看器截图或放大图仅按要求另给。不要修改 JSON 的事件、时间、轨道或核名。含敏感元数据时停止公开，协调安全的重新采集。
- 默认在 `vllm_learning` 对应主题保留优化记录、算子文章和最终 trace，复用现有目录并尊重该仓规则。临时日志、CSV、采样候选和生成脚本留在仓外。未经授权不覆盖既有成果、不删除、不推送、不编辑 PR。公开前分别核实代码提交和资料提交，链接固定到含该文件的资料提交。图注写清算子、版本、后端、形状、采样核、窗口、观察结论与限制。资料变更不得混入算子 PR。

## 已核对的正反例

[FP4 历史样本](https://github.com/Chenyifei01/vllm_learning/blob/d3b59ea7d95cae44c01de1ca869a0af42a67d0c8/quant_fp4_pack/trace.json) 的 SHA-256 为 `156a7dac46fbd2f934ae838e1fbd56603cc7c1e8b9f68ac0effc851766d7bc1f`。历史归档标注算子提交 `cd8695b`。两笔任务同名 `quant_fp4_bytes_kernel`，均有子块超过 108 可能丢失数据的告警，日志未注明后端。

- 任务 0 对应 Pack 输入 8192×8192，四槽、调度 56 核。同次任务 35.047001 µs，最长可见跨度 34.298 µs。12 个采样向量核共 919 段，计算与搬运重叠率约 40.748 / 42.147 = 96.68%。代表核 `core5.veccore0` 在 16.730–16.849 µs 同时搬入、计算和写回。结论限于本次采样。
- 任务 1 对应 Unpack 输入 8192×4096，有 10 个采样核缺轨，最长可见跨度仅占同次时长的 23.67%，排除。
- 复核原始目录时可给脚本传 `--kernel quant_fp4_bytes_kernel --blocks 56 --aiv 12 --aic 0`。单独读取归档 JSON 会提示缺 CSV，需按上方校验和核对。独立时延 34.9215 µs 来自 `5676e91` 的另一批设备计时，不能混记为这份 trace 的测量结果。
