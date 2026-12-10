# 03 加深流水：多缓冲、Persistent 与手动流水

> 本章目标：理解 Ascend 上"搬入 / 计算 / 搬出"为什么要重叠，掌握
> `T.Pipelined + annotate_buffer_versions` 的最小用法，知道流水深度受什么
> 约束、什么时候更深反而更慢。

## 0. 流水模型

一个 tile 的生命周期有三段，分别跑在三条 pipe 上：

```text
GM --MTE2--> UB --VECTOR--> UB --MTE3--> GM
     搬入         计算          搬出
```

**单缓冲**时，同一块 UB 上有严格依赖：

```text
load(i) → compute(i) → store(i) → load(i+1) → compute(i+1) → ...
```

`compute(i)` 等 `load(i)` 完成；`load(i+1)` 又要等 `store(i)` 把 UB 腾出来
（WAR）。三条 pipe 互相等，时间接近三段之和。

**多缓冲**给同一逻辑 buffer 分配 N 份物理副本，流水相邻迭代用不同副本：

```text
load(i+1) 与 compute(i)、store(i-1) 同时进行
```

在 TileLang 里最小闭包是两行：

```python
x_ub = T.alloc_shared((sub_M, block_N), dtype)
T.annotate_buffer_versions({x_ub: num_stages})   # 物理副本数

for s in T.Pipelined(steps, num_stages=num_stages):
    T.copy(X[row0 : row0 + sub_M, col0 : col0 + block_N], x_ub)   # 搬入
    with T.SimdVF(): ...                                          # 计算
    T.copy(x_ub, Y[row0 : row0 + sub_M, col0 : col0 + block_N])   # 搬出
```

- `T.Pipelined(steps, num_stages=N)` 把循环拆成 prologue / steady / epilogue，
  自动插入 MTE2/VECTOR/MTE3 的事件同步；
- `T.annotate_buffer_versions({buf: N})` 固定物理版本数；不写时编译器会按
  依赖自动选，`num_stages` 是自动版本选择的上界；
- 需要保留跨迭代 stage 偏移（或手工非零 `T.Stage`）时加
  `annotations={'enable_offset': True}`（见 `rope`、`per_token_cast`）；
  默认 `enable_offset=False` 会把每轮各 pipe 的 start time 约束在一个 II 内。

**约束**：`每份 buffer 字节 × 版本数 + 其它常驻 buffer ≤ UB 预算`。
Ascend 950 的 UB 是 248 KiB，开 `T.SimtVF` 时另有 32 KiB 线程上下文，
可用计划约 216 KiB。深度首先是被容量卡住的，不是想开多深就多深。

---

## 1. 基准实验：sinh 的五组单变量对照

`sinh算子精度实战` 把优化拆成两个递进版本，并在一轮采集窗口内做了单变量对照。
基线是 1024×1024 fp32、必做版 128×256 单缓冲。

> 两个 SIMD 脚本现在默认 4096×4096（512 个 block，约 9 个 block/核），
> 为的是让流水图有多轮迭代；复现下面的 1024 表要加 `--m 1024 --n 1024`。
> 4096 的 SIMD / 多缓冲流水采集在 `perf_data/simd_4096/` 与
> `perf_data/simd_pipelined_4096/`（54.936 / 47.192 µs，2026-12-10），
> 与 1024 表不是同一窗口，不要混算。

### 1.1 只做多缓冲（`sinh_simd_pipelined.py`）

```python
x_ub = T.alloc_shared((sub_M, block_N), dtype)       # 64×256 = 64 KiB
T.annotate_buffer_versions({x_ub: num_stages})       # 2 份 = 128 KiB

for s in T.Pipelined(steps, num_stages=num_stages):  # steps = 128//64 = 2
    T.copy(X[row0 : row0 + sub_M, col0 : col0 + block_N], x_ub)
    with T.SimdVF(): ...                             # 与必做版完全相同的计算
    T.copy(x_ub, Y[row0 : row0 + sub_M, col0 : col0 + block_N])
```

> `sinh_simd_pipelined.py` 的调试打印已放在 `--print-ub` 开关后面，默认关闭；
> 材料里的 4.754 µs 是不开打印的版本。采性能时不要加 `--print-ub`。

### 1.2 固定核数 + 多缓冲（`sinh_simd_persistent.py`）

```python
core_num = get_aiv_num()                             # Ascend 950DT = 56
with T.Kernel(core_num) as cid:
    x_ub = T.alloc_shared((block_M, block_N), dtype)
    T.annotate_buffer_versions({x_ub: num_stages})
    for tile in T.Persistent([num_tiles], core_num, cid, num_stages=num_stages):
        T.copy(X[...], x_ub)
        with T.SimdVF(): ...
        T.copy(x_ub, Y[...])
```

### 1.3 实测（同一采集窗口，1024×1024 fp32）

| 编号 | 实现 | block 数 | 核内搬运块 | stages | Task Duration | AIV 峰值 | MTE2 峰值 |
|---|---|---|---|---:|---:|---:|---:|
| E0 | 必做版 128×256 | 32 | 128×256 | 1 | 6.040 µs | 5.459 | 2.180 |
| E1 | 只做多缓冲 | 32 | 2 × 64×256 | 2 | **4.754 µs** | 4.108 | 2.216 |
| E2 | persistent，32 核 | 32 | 64×256 | 2 | 4.772 µs | 4.176 | 2.213 |
| E3 | persistent，56 核 | 56 | 64×256 | 2 | **4.711 µs** | 4.137 | 2.350 |
| E4 | persistent，56 核 | 56 | 64×256 | 1 | 6.579 µs | 5.987 | 2.649 |
| E5 | persistent，32 核 | 32 | 64×256 | 1 | 6.541 µs | 5.925 | 2.658 |

单变量结论：

| 对比 | 只改了什么 | 结果 |
|---|---|---|
| E0 → E1 | 加多缓冲（grid、切分不变） | 6.040 → 4.754 µs，**−21%** |
| E5 → E2 | 加多缓冲（32 核、64×256 不变） | 6.541 → 4.772 µs，**−27%** |
| E4 → E3 | 加多缓冲（56 核、64×256 不变） | 6.579 → 4.711 µs，**−28%** |
| E2 → E3 | 核数 32 → 56（都有多缓冲） | 4.772 → 4.711 µs，≈1%（噪声内） |
| E5 → E4 | 核数 32 → 56（都单缓冲） | 6.541 → 6.579 µs，≈0 |
| E1 ↔ E2 | 同 32 核、同 64×256、同 2 版本 | 4.754 vs 4.772 µs，≈0.4% |

**多缓冲是唯一稳定、可复现的收益**：三组对照都是 −21%~−28%，而 vec 峰值
基本不变（1.28~1.32），说明省下来的是被 VECTOR 盖住的搬运时间。

### 1.4 4096×4096：固定核数开始有净收益

| 配置 | block 数 | Task Duration |
|---|---|---:|
| E0 必做版 128×256，单缓冲 | 512 | 56.595 µs |
| E1 多缓冲 64×256×2 | 512 | 48.349 µs（**−15%**） |
| 只固定核数（128×256，stages=1） | 56 | 59.470 µs（**+5%**） |
| E3 固定核数 + 多缓冲 | 56 | 46.001 µs（**−19%**） |

固定核数单独用会慢，原因是核内严格串行（第 i+1 个 tile 的 MTE2 等第 i 个
tile 的 MTE3）+ 失去 block-per-tile 的动态负载均衡；多缓冲把串行盖住之后，
固定核数省下的任务下发开销才变成净收益（E3 比 E1 再快约 5%）。

---

## 2. 今天复测：stage 深度扫描

为了给"加深流水"一个可复现的最小实验，2026-12-09 用框架自带的 vecadd 结构
做了一次受控扫描：

- `tilelang/examples/ascend/example_vecadd.py` 的 `vector_add`，改为可传入
  `tile` 与 `num_stages`；
- N = 2^30 fp32，64 个 block，SIMD 计算区，`T.Pipelined` + 多版本 UB；
- 同一脚本、同一采集窗口顺序运行（msprof 后端，warmup=30，repeat=10）。

### 2.1 固定 tile=4096，只改 stage

> 下表的 "UB 计划" 按 `3 个 buffer × tile × 4 B × stages` 估算，不含对齐和
> 其它常驻量；脚本用它做容量筛选（>216 KiB 跳过）。

| stages | UB 计划 | Task Duration | 有效带宽 |
|---:|---:|---:|---:|
| 1 | 48 KiB | 8276.81 µs | 1556.75 GB/s |
| 2 | 96 KiB | 5697.52 µs | 2261.49 GB/s |
| 3 | 144 KiB | **5122.20 µs** | **2515.50 GB/s** |
| 4 | 192 KiB | 5380.16 µs | 2394.89 GB/s |

- **1 → 2：−31%**，最陡的收益，单缓冲的串行被打破；
- **2 → 3：−10%**，还有余量；
- **3 → 4：+5% 回退**；UB 已占到 192 KiB，可能是 prologue/epilogue、
  多版本同步或调度开销开始吃回去（具体归因需要 profiler 再确认）。

### 2.2 固定 stages=2，只改 tile

| tile | UB 计划 | Task Duration | 有效带宽 |
|---:|---:|---:|---:|
| 2048 | 48 KiB | 7244.75 µs | 1778.52 GB/s |
| 4096 | 96 KiB | 5694.54 µs | 2262.68 GB/s |
| 8192 | 192 KiB | **5326.31 µs** | **2419.10 GB/s** |

- 2048 → 4096：−21%，小 tile 的 DMA 太碎、迭代次数太多；
- 4096 → 8192：−6.5%，继续变大收益递减，而且 8192 已经用掉 192 KiB，
  没有空间再开第 3 版。

### 2.3 深度与 tile 的取舍

注意一个反直觉结果：

```text
tile=4096, stages=3：5122.20 µs（144 KiB）
tile=8192, stages=2：5326.31 µs（192 KiB）
```

**不是 tile 越大越好，而是"能留出流水深度"的 tile 更好**。8192 的单次
DMA 更大，但只能开 2 版；4096 虽然单次小一点，却能开 3 版，把搬运盖得更
彻底。

> 重复测量：tile=8192/stages=2 在本脚本跑了两次（5285.46 与 5326.31 µs），
> 差 0.8%，是共享设备的正常漂移。所有跨行比较都在同一脚本窗口内完成。
>
> 这个扫描是**带宽受限**样例；计算更重的 kernel（如 sinh、attention）的
> 最佳深度可能不同，必须按自己的 kernel 和 shape 重新扫，不能直接抄 2/3/4。

---

## 3. ops 里的流水配置：不是拍脑袋，是算出来的

### 3.1 RoPE：快路径 4 级，慢路径 1 级

`ops-tilelang/src/cann_ops_tilelang/attention/rope_kernel.py:53`

```python
num_stages = 4 if use_simd_fast_path else 1
...
x_ub = T.alloc_shared((heads_per_tile, padded_head_size), dtype)
cos_sin_ub = T.alloc_shared((padded_half_d * 2,), 'float32')
T.annotate_buffer_versions({x_ub: num_stages, cos_sin_ub: num_stages})

for task_id in T.Persistent(
    [seqlen * head_tiles], num_cores, core_id, group_size=1,
    num_stages=num_stages, annotations={'enable_offset': True},
):
    ...
```

- SIMD 快路径的 tile 小（`heads_per_tile` 受 `32 * 1024 // row_bytes` 约束），
  4 份放得下，且 cos/sin 与 x 同为多版本，搬运能完全重叠；
- SIMT 通用路径的 tile 大（`max_heads_per_tile = 32`），再开 4 版会超 UB，
  所以退回 1 级，靠 SMID 指令本身和 block 间并行。

### 3.2 per-token cast：stage 由 hidden 决定，tile 搜索按 stage 预算

`ops-tilelang/src/cann_ops_tilelang/quant/per_token_cast_and_cast_back_kernel.py:123`

```python
num_stages = 4 if hidden >= 2560 else 3

block_m, block_k, tile_width = _get_block_shape(
    hidden, dtype, num_stages, num_per_channels, n_cores
)
```

`_get_block_shape`（同文件 `:60`）内部先算每个 stage 的预算，再搜
(block_k, tile_width, block_m)：

```python
stage_budget = 248 * 1024 // num_stages
...
for block_m in range(32, 0, -1):
    num_sf = align(block_m * (block_k // tile_width) * 8, 64)
    ub_usage = block_m * align(block_k, 128) * dtype.bits // 4 + num_sf * 12
    if ub_usage <= stage_budget:
        ...
```

另外有一个 `_parallelism_cap`：小 batch 时，如果按 UB 能开的最大 `block_m`
会让 tile 数少于核数，就主动**减小** `block_m`，让所有 vector core 都有活干，
避免"最后一波只有几个核"：

```python
def _parallelism_cap(block_m, block_k, hidden, n_cores):
    """Cap block_m to maximise wave utilisation for small batch sizes.

    When the UB-fitted block_m would produce fewer tiles than n_cores
    for a 512-token batch, reducing block_m can increase the tile count ...
    """
```

### 3.3 SwiGLU：普通版 3 级，融合量化版 2 级

```python
# quant/swiglu_forward_kernel.py
num_stages = 3
...
T.annotate_buffer_versions({xl_ub: num_stages, xr_ub: num_stages,
                            out_ub: num_stages})

# 融合量化版（同一文件后半）
num_stages = 2
T.annotate_buffer_versions({
    xl_ub: num_stages, xr_ub: num_stages, value_ub: num_stages,
    out_ub: num_stages, amax_ub: num_stages,
    sf_storage_ub: num_stages, sf_inv_ub: num_stages,
})
```

融合版要同时给 7 个 buffer 开版本，UB 更紧，所以深度从 3 降到 2；这是
"融合换深度"的典型权衡。

### 3.4 Embedding：按行宽选 tile/版本，ids 流式搬入

**embedding_lookup**（`tensor/embedding_lookup_kernel.py`）：

- 行宽 ≥12 KiB：4 行 × 3 版本；
- 4–12 KiB：12 行 × 2 版本（放不下则 8 行）；
- <4 KiB：8 行 × 4 版本；
- 行宽不是 32 B 整数倍：退化为 1 行 × 2 版本。

行循环本身再开 `T.Pipelined(tile_rows, num_stages=plan.versions)`，
tile 循环用 `T.Persistent(..., num_stages=2)`。

**embedding_grad_reduce** 的预算更极端：一行 `hidden × element_size` 就是
流水粒度，`hidden=7168` bf16 时，最终版把 208 KiB 计划切成（该算子的仓内
报告口径是 208 KiB；通用预算是 248 − 32 = 216 KiB，不同算子留的余量不同）：

```text
ids/列表    约 67 KiB
累加行      2 版本 = 56 KiB
主源行      4 版本 = 56 KiB
fold 源行   2 版本 = 28 KiB
合计        约 207 KiB
```

关键取舍：

- **ids 不常驻 UB**：32768 个 int32 要 128 KiB，会把行流水压到单缓冲
  （实测慢 14–29%），所以按 2048/1024/512 分块流式搬入；
- **累加行固定 2 版本**：store 管单版本已饱和，更深只浪费 UB；
- **主源行最多 4 版本**，放不下时依次降 fold 源行、主源行；
- **P3 两拍读前瞻被回退**：显式前瞻 + 2 版本环比基线慢 4.97%，因为
  基线 3–4 版本的 `src` 环已经让下一行 load 提前发出。

### 3.5 手动流水：auto schedule 表达不了时

`attention/kv_index_cat_kernel.py` 关掉自动调度
（`TL_ENABLE_AUTO_SCHEDULE: False`），用 2 个 slot 和显式 flag 做 ping-pong：

```python
data_ub = T.alloc_shared((num_stages, rows_per_task, block_size), dtype)

for stage in T.serial(num_stages):
    T.ascend_set_flag('MTE3_MTE2', stage)

for bid_l in T.Persistent([...], num_cores, pid, group_size=1, num_stages=0):
    slot_l = (bid_l // num_cores) % num_stages

    T.ascend_wait_flag('MTE3_MTE2', slot_l)
    T.copy(kv_index[...], data_ub[slot_l, ...], l2_cache_ctrl='NOTALLOC_KEEP')
    T.ascend_set_flag('MTE2_MTE3', slot_l)

    T.ascend_wait_flag('MTE2_MTE3', slot_l)
    T.copy(data_ub[slot_l, ...], kv_index_out[...], l2_cache_ctrl='NOTALLOC_KEEP')
    T.ascend_set_flag('MTE3_MTE2', slot_l)
```

要点：

- `T.Persistent(..., num_stages=0)` 明确关掉自动流水，slot 由
  `(bid // num_cores) % num_stages` 手动轮转；
- flag 的 ID、初始化、复用、收尾必须成对完整，否则会死锁或读到旧数据；
- 只有自动调度确实表达不了（多写者、特殊顺序、跨阶段手工 handoff）时才
  走这条路；能用 `T.Pipelined`/`T.Persistent` 就不要手写 flag。

---

## 4. 调参步骤（建议按这个顺序）

1. **算预算**：`每份 buffer 字节 × 版本数 + 常驻 buffer ≤ 216 KiB`
   （开 SIMT 时）。先把明显放不下的组合排除。
2. **选 tile**：从行宽/列宽对齐和 DMA 粒度出发，保证单次搬运别太碎；
   用 2 版本做基线扫描（sinh 的 2048/4096/8192 就是例子）。
3. **加深度**：在 UB 允许的范围内逐级加 stage，直到收益 <5% 或开始回退。
4. **再考虑 persistent**：tile 数远大于核数时才开；且必须建在多缓冲之上。
5. **同窗口 A/B**：每次只改一个变量，至少重复一次，记录原始 msprof 数据。
6. **看生成代码**：确认版本数、flag、屏障真的按预期生成了；"源码里看起来
   有流水"不等于"硬件上真的重叠"。

---

## 5. 反例与边界

| 反例 | 现象 | 原因 |
|---|---|---|
| 单缓冲 + 小 tile | sinh 64×256 单缓冲比 128×256 单缓冲慢 8%（6.579 vs 6.040 µs） | DMA 变碎，又没有流水盖住 |
| 固定核数单独用 | sinh 4096²：56.595 → 59.470 µs（+5%） | 核内串行 + 失去动态负载均衡 |
| 更深 stage | vecadd tile=4096：stage 3 → 4 慢 5%（5122 → 5380 µs） | UB 逼近上限；归因需 profiler（prologue/epilogue/同步/调度） |
| 显式两拍前瞻 | embedding_grad_reduce：慢 4.97% | 挤占源版本深度，基线已覆盖延迟 |
| stage 超过 UB | 编译期/启动期报 `dynamicShareMemSize is invalid` | 每份 128 KiB × 2 = 256 KiB > 248 KiB |

---

## 6. 检查清单

1. 你的 kernel 里，load/compute/store 各占多少时间？msprof 的 MTE2/VEC/MTE3
   占比是多少？
2. 单缓冲下最长的等待是哪一段？多缓冲能盖住它吗？
3. 每份 buffer 多少字节？最多能开几版？开到第几版开始回退？
4. 你的 tile 是"大到 DMA 高效"还是"小到能开深流水"？有没有测过中间点？
5. 固定核数带来了什么、失去了什么？tile 数是否远大于核数？
6. 生成的代码里，版本数、flag、prologue/epilogue 是否符合预期？
7. 这次 A/B 是否在同一采集窗口内？重复测量差多少？
