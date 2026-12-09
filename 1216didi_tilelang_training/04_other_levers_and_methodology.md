# 04 其他调优杠杆与测量方法论

> 本章是"工具箱 + 避坑指南"：tile/核数/选路、编译器提示、以及如何把
> 测量做对。前 3 章讲"改什么"，这一章讲"怎么判断该改什么"。

## 0. 先分类，再选杠杆

拿到一个 kernel，先判断它属于哪一类：

```text
时间花在哪？
├─ MTE2/MTE3 饱和 → 访存受限
│    ├─ 实际字节 > 逻辑字节？ → 减少搬运（第 01 章）
│    ├─ 小 DMA 太多？        → 加大 tile、提高对齐
│    └─ 已经贴屋顶？         → 停手，换算法或改契约
├─ VECTOR 饱和 → 计算受限
│    ├─ 指令效率低？         → SIMD / 换指令 / 减少跨 lane 归约
│    ├─ 算了无用结果？       → 减少冗余计算（第 01 章）
│    └─ 搬算没重叠？         → 加深流水（第 03 章）
├─ SCALAR/同步占比高 → 调度受限
│    ├─ 每行一个屏障/守卫？  → T.assume / T.assume_no_conflict
│    ├─ 任务太碎？           → persistent / 合并 tile
│    └─ 核间等待？           → 改数据划分，避免栅栏
└─ 启动/尾波占比高 → 并行度受限
     ├─ tile 数 < 核数？     → 减小 tile、提高波利用率
     └─ 核数没吃满？         → 调整 grid / persistent
```

---

## 1. Tile 形状与波利用率

### 1.1 大 tile 不一定好：小 batch 要主动减小 tile

per-token cast 的 `_parallelism_cap` 是一个很实用的启发式：按 UB 能开的最大
`block_m` 可能让小 batch 的 tile 数少于核数，最后一波只有几个核在跑。此时
**减小** `block_m` 反而更好：

`ops-tilelang/src/cann_ops_tilelang/quant/per_token_cast_and_cast_back_kernel.py:17`

```python
def _parallelism_cap(block_m, block_k, hidden, n_cores):
    """Cap block_m to maximise wave utilisation for small batch sizes.

    When the UB-fitted ``block_m`` would produce fewer tiles than ``n_cores``
    for a 512-token batch, reducing ``block_m`` can increase the tile count
    so that all vector cores are kept busy without leaving a near-empty last
    wave.  The search picks the ``block_m`` (1 .. ``block_m``) whose tile count
    gives the highest wave utilisation, breaking ties toward larger ``block_m``
    (less overhead for large batches).
    """
```

衡量指标：`tiles / (waves × n_cores)`。目标是让最后一波别太瘦。

### 1.2 按行宽分档：没有一套 tile 通吃

embedding_lookup 的经验表（01 章代码）：

| 行宽 | tile 行数 | 版本数 |
|---|---:|---:|
| ≥ 12 KiB | 4 | 3 |
| 4–12 KiB | 12（放不下则 8） | 2 |
| < 4 KiB | 8 | 4 |
| 非 32 B 对齐 | 1 | 2 |

这组数字是在 Ascend 950 上扫出来的，换硬件/换 shape 要重新扫。把它写成
`_initial_tile` + `_fitting_tile` 两级：先给经验起点，再按 UB 预算收缩。

### 1.3 Persistent 的 `group_size`

`T.Persistent(domain, wave_size, index, group_size=..., num_stages=...)`
按 wave 把 tile 分给常驻核。`group_size` 控制同一波内相邻任务的聚合方式：

- `group_size=1`：严格按 wave 顺序领任务（大多数算子）；
- per-token FP8 样例用 `group_size=ceildiv(num_groups, group_block)`，
  让同一个 token 的多个 group 落在相邻任务，提升 UB/L2 局部性；
- 具体语义以 `tilelang/ascend/language/loop.py` 的 `Persistent` 为准，
  调之前先看生成的任务映射。

---

## 2. 按形状选算法，而不是一套 kernel 打天下

cross-entropy 是一个典型：同一个数学语义，按 `n`（行数）、`v`（vocab）、
`k`（vocab 分块数）、dtype、reduction 在 5+ 个实现间选路。

`ops-tilelang/src/cann_ops_tilelang/loss/cross_entropy.py:73`

```python
route = _whole_row_route(n, v, block, cores, reduction, waves)
if route:
    if reduction == 'sum':
        return _partial_sum(...)
    return _whole_row_mean(...)
row_work = waves * v
...
if k > 1:
    fused, fused_block, slots = _fused_route(v, k, n, cores, row_work, element_size)
    if fused:
        return _launch_fused(...)
...
if uses_small:
    _batched_small_kernel(...)
elif n >= cores or k == 1 or row_work <= ...:
    _launch_rows(...)
else:
    _launch_chunks(...)
```

实现模块：`loss/impl/cross_entropy_{chunk,row,counted,reduce,simd}.py`。

**收益**：避免"小 batch 走大 vocab 的分块路径"或"大 vocab 走整行 SIMD"
这类错配；**代价**：代码量和测试矩阵翻倍。判断是否值得：

- 形状跨度是否真的很大（如 vocab 1K ~ 129K、行数 1 ~ 65536）？
- 每条路径是否有明确的性能拐点（用 benchmark 扫出来）？
- 维护者能否承受 N 条路径的正确性覆盖？

> 调参前先确认当前形状实际走了哪条路。可以在选路处打日志/断点，
> 否则可能优化了一个根本不执行的 kernel。

---

## 3. 编译器提示与开关

### 3.1 `T.assume` / `T.assume_no_conflict`

**用途**：把运行期才知道的事实告诉调度器，删掉多余的屏障/守卫。

```python
for i in T.Pipelined(ub.pos[_POS_SINGLE], num_stages=plan.src_versions):
    T.assume_no_conflict(args.output)                    # 这些写互不别名
    T.assume(ub.plain_tok[i] >= 0 and ub.plain_tok[i] < args.n)
    T.assume(ub.plain_row[i] >= 0 and ub.plain_row[i] < plan.num_rows)
    T.copy(args.grad_out[ub.plain_tok[i], :], ub.src)
    T.copy(ub.src, args.output[ub.plain_row[i], :])
```

**收益**：embedding_grad_reduce 生成源码里的逐行 MTE3 屏障和边界守卫降为 0；
是"单次命中直写"那 −16% 的重要组成部分。

**风险**：假设不成立就是未定义行为（越界/别名写）。只在能证明时使用，
并在测试里覆盖边界。

### 3.2 `T.annotate_layout`

SIMT 场景下手动指定 fragment 的线程/索引映射，保证 UB 访问连续。per-token
FP8 样例（`tilelang/examples/ascend/example_per_token_cast_to_fp8.py`）：

```python
T.annotate_layout({
    y_local: T.Fragment(
        (block_groups, group_size),
        forward_thread_fn=lambda i, j: (i % 32) * 32 + (j // 2) % 32,
        forward_index_fn=lambda i, j: (i // 32) * 4 + (j // 64) * 2 + j % 2,
    )
})
```

注释解释了映射的意图：每个 warp 处理两条 64 值 strip，每条 lane 拥有一个
`float2`，从而在 UB 上形成连续访问。

### 3.3 VF / Task 的 latency 注解

`T.SimdVF(latency=...)` / `T.SimtVF(latency=...)` 给调度器一个实测的
VF 周期成本，避免它低估/高估计算段。per-token FP8 样例里直接写了来源：

```python
# VF-call cycles: CANN 9.2 / npusim Ascend950, one AIV.
# Maximum over group_block=8/16/32/64 with inputs ready in UB.
with T.SimdVF(latency=1873):
    ...
```

`T.Task(latency=..., ii=...)` 可以对一个完整任务覆盖输出延迟和最小发起
间隔；约束是 `latency >= ii > 0`。这类注解只影响调度，不影响正确性，但
错误的估计会带来更差的 schedule——改完要重新验证和测量。

### 3.4 L2 cache 策略

`T.copy(..., l2_cache_ctrl='NOTALLOC_KEEP')` 用于流式数据：不让它把 L2
占满，保留给真正复用的数据。per-token cast 和 kv_index_cat 都用了：

```python
T.copy(x[...], x_ub[...], l2_cache_ctrl='NOTALLOC_KEEP')
```

默认策略：`T.copy` GM→L1/UB 是 `NORMAL_FV`，UB→GM 是 `NOTALLOC_CI`；
`T.dual_copy` UB→GM 是 `NORMAL_FV`。策略名大小写不敏感，具体映射见
`tilelang/ascend/language/copy_op.py`。

### 3.5 Pass configs

常见开关（按需，不要无脑全开）：

| 开关 | 作用 | 示例 |
|---|---|---|
| `TIR_DISABLE_VECTORIZE: True` | 关闭 TIR 自动向量化，避免与显式 SIMD 冲突 | rope、prompt_logprobs |
| `TL_DISABLE_DATA_RACE_CHECK: True` | 关掉数据竞争检查（已手工保证） | rope、cache |
| `TL_ENABLE_AUTO_SCHEDULE: False` | 走全手动调度/flag | kv_index_cat |
| `TL_ENABLE_FAST_MATH: True` | 快速数学（精度换速度） | per-token FP8 样例 |
| `TL_ENABLE_AUTO_SCHEDULE: True`（默认） | 自动任务排序/同步/多缓冲 | 大多数算子 |

`TL_ENABLE_FAST_MATH` 会影响精度，量化/近似场景要单独评估；不要默认打开。

---

## 4. 测量方法论：比优化本身更重要

### 4.1 先量屋顶

优化前先测同 shape 的"纯搬运"上限，知道还剩多少空间：

| 算子/场景 | 屋顶 | 实测 | 利用率 |
|---|---|---:|---:|
| Hadamard `4×4096×16×128` BF16 | 同卡饱和带宽 **3043.69 GB/s** | 2528.88 GB/s | **83.1%** |
| embedding_lookup 全表 | 同形 D2D copy **3002 GB/s** | **3051 GB/s** | ~100% |
| embedding_grad_reduce 纯写 | 纯写微基准 **3.41 TB/s** | 未命中清零 **3.17 TB/s** | **93%** |
| embedding_grad_reduce 全表 | 综合读+写+随机 | 2.68 TB/s | 受随机行读限制 |

屋顶数据来源：`ops-tilelang/docs/hadamard_transform/README.md`、
`docs/adamw_update/README.md`、embedding 相关 commit message。
换硬件/换 shape 要重测屋顶，不要复用别人的数字。

### 4.2 同窗口 A/B，一次只改一个变量

sinh 的教训：同一份代码上午 7.558 µs、中午 6.040 µs，差 **20%**。因此：

- 所有对比行必须在同一采集窗口内重采基线；
- 一次只改一个变量（tile、stage、核数、SIMD/SIMT 不要一起动）；
- 至少重复一轮，报告区间而不是单个最小值；
- 记录设备是否共享、是否有其它任务、CANN/torch_npu/tilelang 版本。

### 4.3 看 pipe 归因，不只看总时长

msprof 的 `PipeUtilization.csv` 给 MTE2/MTE3/VECTOR/SCALAR 的忙时间与占比。
两个例子：

- embedding_grad_reduce：去掉单次命中行的 fp32 绕行后，VEC 占比
  53.9% → 14.1%，瓶颈从计算转到"读段 + 写段"；后续优化就该盯 MTE2/MTE3，
  而不是继续抠向量指令；
- sinh：SIMD 21.4% vec vs SIMT 38.4% vec，但 SIMT 总时长更长——要看
  `aiv_vec_vf_ratio` 与 `aiv_vec_simt_vf_ratio` 的归属，不能只看总数。

### 4.4 对账：CSV 与 trace 必须一致

同一个 OPPROF 目录里：

```text
PipeUtilization.csv 的 aiv_vec_time / aiv_mte2_time / aiv_mte3_time
应当与 trace.json 中 VECTOR / MTE2 / MTE3 的区间长度一致
```

对不上（例如 CSV 里 `vec_time=0`，trace 里却有 3.4 µs 的 VECTOR）说明这次
采集是坏的；设备上有别的任务时出现过这种情况，且 msprof 仍会打印
`All task success`。这种数据直接作废重跑，不要照着填表。

### 4.5 记录可复现信息

至少记录：

- 代码版本（git commit / kernel sha256）；
- tilelang、CANN、torch_npu、torch 版本；
- 设备型号与是否共享；
- shape、dtype、stride、scalar 参数；
- tile、核数、stage、版本数、L2 策略；
- 计时边界（是否含分配/初始化/多 kernel）；
- warmup/repeat、聚合方式（中位数/最小值）、原始 CSV/trace 路径。

embedding_grad_reduce 的文档甚至记录了 A/B 两臂的 kernel sha256 和驱动
逐轮核对的结果，这是"可复现"的好例子。

### 4.6 常见测量陷阱

| 陷阱 | 后果 | 对策 |
|---|---|---|
| 跨会话比百分比 | 把 20% 设备漂移算成优化收益 | 同窗口重采基线 |
| 一次改多个变量 | 归因错误 | 单变量 + 反向顺序再测 |
| 只测一次 | 共享设备噪声 | 重复 3 轮取中位数 |
| 把模拟周期当实测 | 模型 II 好看，端到端没变 | 以设备 `Task Duration` 为准 |
| 忘记 L2 flush 不支持 | `do_bench` 直接报 207000 | 本机按历史口径 patch 为 no-op，并注明 |
| 只看 kernel 时间不看端到端 | 多 kernel/分配/同步被漏掉 | 明确计时边界，两种都报 |

---

## 5. 一个可复用的调优记录模板

```markdown
## 实验 <编号>：<一句话假设>

- 基线 commit / kernel sha：
- 设备 / CANN / torch_npu / tilelang：
- shape / dtype / stride：
- 唯一变量：
- 其它固定项（tile、核数、stage、L2 策略）：
- 计时方式（msprof / do_bench / warmup / repeat）：
- A 臂结果：<中位数> µs，pipe：MTE2 x% / VEC y% / MTE3 z%
- B 臂结果：<中位数> µs，pipe：...
- 结论：采纳 / 回退 / 不确定（需要更多样本）
- 原始数据路径：
```

把它贴在 PR 描述或 `docs/` 里，比事后回忆可靠。

---

## 6. 检查清单

1. 你的 kernel 是访存受限、计算受限、调度受限还是并行度受限？依据是哪张表？
2. 同 shape 的屋顶是多少？当前利用率多少？还有多少空间？
3. 最近一次优化是单变量吗？基线是同窗口重采的吗？
4. msprof 的 pipe 归因和你的假设一致吗？CSV 与 trace 对得上吗？
5. 你用的 tile/stage/核数数字是扫出来的，还是抄来的？换 shape 后重扫了吗？
6. 有没有把"结构性收益"（少几次 launch、少几次 GM 往返）当成实测收益？
7. 你的结论能否被另一个同事按记录复现？
