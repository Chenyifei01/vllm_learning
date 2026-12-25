# FP4 Pack 流水图

[PR 配图 PNG](trace.png) · [原始 trace.json](trace.json) · [生成脚本](render_trace.py)

## PR 图注

![Ascend 950DT 上 8192×8192 FP4 Pack 的四条流水及 14 到 20 微秒局部放大](trace.png)

在 Ascend 950DT 上，`quant_fp4_pack` 将 8192 × 8192 个原始编码打包为 32 MiB，单次读取 64 MiB。内核调度 56 个向量核，使用四槽缓冲。图中绿色为搬入，紫色为向量计算，橙色为写回。放大 14–20 µs 可见，向量计算和写回期间搬入仍在持续。12 个采样核可见的向量忙时中，**96.7% 与数据搬运重叠**。

## 采样范围

本次实机采集对应 [ops-tilelang 的 cd8695b](https://gitcode.com/Will_09/ops-tilelang/commit/cd8695ba45fced745a01704cc8e6043480c2c5a8)。从公开接口发射，按 Pack、Unpack 顺序分别采样。两个方向的输入和输出均经过 CPU 逐字节核验。两次发射的设备内核同名，按发射顺序取编号 0 的 Pack。Unpack 的采样有缺失，未拼接至此图。

- `trace.json` 直接来自 msopprof 的 PipeTimeline，保留所有采样核与原始时间戳。SHA-256 为 `156a7dac46fbd2f934ae838e1fbd56603cc7c1e8b9f68ac0effc851766d7bc1f`。文件可直接导入支持 Chrome Trace Event 格式的查看器。
- 12 个采样核均有四条轨道。共 919 个可见区间，MTE2、VECTOR、MTE3、SCALAR 分别有 12、325、303、279 个。连续工作可合并为一个区间，区间数量不代表指令数。每核可见跨度为 30.173–34.298 µs。多个样本中优先选用轨道齐全、可见跨度和独立计数器读数相符的采集。
- 静态图按每核首个活动至末个活动的可见跨度排序，选择距中位数 33.616 µs 最近的核。两核等距时按核名选取。上图展示 `core5.veccore0` 的全程采样，下图只改变时间范围，保留相同轨道和事件。图中忙时只统计可见区间。原始采样末端未闭合的标量记录没有补画。
- 对每个核分别求搬入和写回时间的并集，再与该核的向量计算时间取交集。跨核累加交集后除以跨核累加的向量忙时，得到 40.748 / 42.147 ≈ 96.7%。搬入、写回同时工作时只计一次。此数值描述采样中的时间重叠。设备时延和带宽另用[轮换输入的独立测量](README.md#六个性能用例)。
- PipeTimeline 采用 Chrome Trace Event 格式，`ts` 和 `dur` 以微秒记录。`displayTimeUnit` 是查看器的显示精度选项。上图使用原始相对时间，横轴单位为 µs。

## 复现

在已启用目标版本 ops-tilelang 和昇腾开发环境的终端进入本目录，先确保当前设备已由调用方选定且无其他采集任务。以下命令使用全新的输出目录，避免覆盖已选样本。

```bash
run=$(mktemp -d)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset OPS_TILELANG_NUM_VECTOR_CORES TILELANG_DEFAULT_TARGET TILELANG_EXECUTION_BACKEND
TASK_QUEUE_ENABLE=0 msopprof --aic-metrics=PipeTimeline --warm-up=5 \
    --launch-count=2 --replay-mode=kernel --output="$run" \
    python -Bu profile_pair.py --direction both --rows 8192
```

确认日志中的核数为 56，包含 `Verified pack` 和 `Verified unpack`。检查两个目录中的 `OpBasicInfo` 和流水跨度。只画第一笔 Pack。图形脚本依赖 Pillow、DejaVu Sans 与文泉驿微米黑字体，使用安装了这些依赖的 Python 运行。

```bash
python render_trace.py "$run"/OPPROF_*/quant_fp4_bytes_kernel/0/trace.json --output "$run/pack.png"
python render_trace.py trace.json --output "$run/reference.png"
```

在 PR 中引用流水图时，建议把 PNG、原始 JSON 和本说明的链接固定到同一个提交，方便逐核复核。
