# 02 SIMD / SIMT 混合编程

> 本章目标：分清 Ascend AIV 上的两种向量编程模型，知道什么时候该用哪一种，
> 并掌握"同一 kernel 内混用"的三种真实分工。

## 0. 硬件与编程模型

Ascend 的 Vector Core（AIV）上有 **2048-bit 向量寄存器**。TileLang Ascend
方言提供两种 VF（Vector Function）作用域：

| | `T.SimdVF()` | `T.SimtVF(threads=N)` |
|---|---|---|
| 编程单位 | 向量寄存器 / lane | 线程 |
| 一次处理 | 64 × fp32 或 128 × fp16/bf16 | 由 `T.Parallel` 映射到 N 个线程 |
| 控制方式 | 显式 mask（`pset`）、显式 `vld/vsts/vadd/...` | 标量代码，编译器分配 lane |
| 适合 | 稠密、规整、长向量、可对齐 | 尾块、逐行 gather/scatter、短行、复杂分支 |
| 代价 | 手写 mask/对齐/lane 切分 | 每线程标量指令，`float2`/`expf` 效率低于向量指令 |

关键事实：**SIMT 不是"不用 vector pipe"**。两种 VF 最终都跑在 VECTOR
pipe 上，只是 profiler 分开统计：

- `aiv_vec_vf_ratio`：SIMD-VF 占用；
- `aiv_vec_simt_vf_ratio`：SIMT-VF 占用。

所以看到 `aiv_vec_ratio` 高，不代表用了 SIMD；要看归属字段。

---

## 1. 纯 SIMD vs 纯 SIMT：同一公式、同一切分

以 `sinh(x) = (e^x − e^(−x))/2` 为例，两个文件除了计算区完全一样：
`block_M × block_N` 的 tile、就地更新、单缓冲。

### 1.1 代码

**SIMD 版**（`sinh算子精度实战/sinh_simd.py:48`）：

```python
with T.SimdVF():
    m32 = T.simd.pset(32)          # 64 个 fp32 lane

    for r in T.serial(block_M):
        for c in T.serial(chunks):  # chunks = block_N // 64
            v = T.simd.vld(x_ub[r, c * LANES_FP32])
            ep = T.simd.vexp(v, m32)                       # e^x
            en = T.simd.vexp(T.simd.vneg(v, m32), m32)     # e^-x
            out = T.simd.vmuls(T.simd.vsub(ep, en, m32), 0.5, m32)
            T.simd.vsts(x_ub[r, c * LANES_FP32], out, m32)
```

**SIMT 版**（`sinh_simt.py:38`）：

```python
with T.SimtVF(threads=1024):
    for i, j in T.Parallel(block_M, block_N):
        xf = T.Cast("float32", x_ub[i, j])
        x_ub[i, j] = T.Cast(
            dtype,
            (T.exp(xf) - T.exp(-xf)) * 0.5,
        )
```

生成源码的差异很直观：SIMD 版是 `__simd_vf__` + `simd_inst::vlds_norm /
vexp / vneg / vsub / vmuls / vsts_norm`；SIMT 版是 `__simt_vf__` +
`threadIdx.x` 寻址的 `float2` 读写和标量 `expf`。

### 1.2 实测：SIMD 快 1.33×

`sinh算子精度实战`，1024×1024 fp32，Ascend 950DT，1650 MHz，同窗口背靠背：

| 版本 | Task Duration | AIV 均值 | vec 占用 | MTE2 | MTE3 | 标量 | SIMD-VF | SIMT-VF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SIMD | **7.558 µs** | 6.000 µs | 21.4% | 35.7% | 25.6% | 6.6% | 21.4% | 0 |
| SIMT | **10.153 µs** | 8.854 µs | 38.4% | 27.0% | 16.5% | 8.1% | 0 | 38.4% |

注意两个反直觉点：

1. **SIMT 的 vector 时间反而更高**（3.40 µs vs 1.28 µs）：`float2` 每线程
   只覆盖 2 个 lane，`expf` 也不像 `vexp` 一次 64 lane，指令效率更低；
2. **SIMT 的 vec 占比高，但总时长更长**：因为它的总工作量更大，不是因为
   它更"向量化"。

### 1.3 今日复测：两个更"规整"的例子

2026-12-09 在本机（Ascend 950DT 共享单卡，tilelang `0.1.16+git37d66396`）
复测框架自带的两个样例：

| 样例 | 规模 | SIMT | SIMD | SIMD 收益 |
|---|---|---:|---:|---:|
| vecadd（纯拷贝+加法） | N = 2^30 fp32 | 6578.80 µs / 1958.6 GB/s | **5290.38 µs / 2435.5 GB/s** | +19.6% |
| FP8 per-token 量化 | 8192 × 8192 fp32 | 201.28 µs / 1677.4 GB/s | **155.19 µs / 2175.6 GB/s** | +22.9% |

代码：`tilelang/examples/ascend/example_vecadd.py`、
`example_per_token_cast_to_fp8.py`。两个样例都用了 `T.Pipelined`/`T.Persistent`
+ `T.annotate_buffer_versions`。

> 口径注意：vecadd 是严格的单变量对照（同一个 `vector_add` 函数，只切换
> 计算区）；FP8 样例的 SIMT/SIMD 两条实现还各自选择了不同的 tile 组织
> （SIMT 按扁平 group 分块，SIMD 按 2D row × group_block 分块），所以它
> 是"两条完整实现路径"的对比，不应当作严格的单变量实验。

> 这三个例子的收益（19.6% / 22.9% / 33%）都不是"SIMD 一定快 30%"的定律。
> 收益取决于计算密度、lane 利用率、是否有 SFU 指令（`vexp` vs `expf`）
> 以及搬运是否已经把时间盖住。sinh 是计算密集型，收益最大；vecadd 基本
> 是带宽受限，收益主要来自指令数减少。

---

## 2. 混合模式一：同一 tile 内分阶段

### 2.1 prompt_logprobs：单 kernel、index-first 的 SIMD+SIMT 混合

> 这是本材料里**唯一有完整前后对比**的混合编程案例，来自
> [TileKernels-Nightly PR #99](https://github.com/lwwangcgz/TileKernels-Nightly/pull/99)
> （Ascend 950DT）。代码对应当前 `ops-tilelang` 的
> `sampling/prompt_logprobs_kernel.py`。

任务：对每行，在 `token_index[row, :topk_cnt]` 中找 `prompt_tokens[row]`
最后一次出现的位置，然后输出 `logprobs[row, pos]`。

**混合分工**：

- **主体**：`topk_cnt // 64` 个完整的 64-lane 块，用 SIMD 一次比较、选择、
  记录位置；
- **尾部**：`topk_cnt % 64` 个元素（最多 63 个），交给 SIMT，每线程一行；
- **取数**：`logprobs[row, match_col]` 是数据相关的标量地址，本来就无法
  向量化，放在同一个 SIMT 作用域里最自然。

#### 2.1.1 SIMD 扫描主体：64 lane 一次比较/选择/取最大

```python
with T.SimdVF():
    mask = T.simd.pset(32)
    step_vec = T.simd.vdup(float(vector_length), 'float32', mask)
    for row_offset in T.serial(valid_rows):
        target = T.simd.vld(prompt_tokens_ub[row_offset], dist='BRC_B32')
        matched = T.simd.vdup(float('-1.0'), 'float32', mask)
        pos_vec = T.simd.vld(ramp_ub[0])          # [0..63]，全 kernel 只建一次
        for col_group in T.serial(topk_cnt // vector_length):
            col = col_group * vector_length
            index_chunk = T.simd.vld(token_index_ub[row_offset, col])
            compare_mask = T.simd.vcmp(index_chunk, target, mask, op='eq')
            matched = T.simd.vsel(pos_vec, matched, compare_mask)
            pos_vec = T.simd.vadd(pos_vec, step_vec, mask)
        matched = T.simd.vcmax(matched, mask)     # 64 lane 一次取最大位置
        T.simd.vsts(match_ub[row_offset], matched, mask, dist='ONEPT_B32')
```

- `target` 用 `BRC_B32` 广播加载，一行只做一次；
- `ramp_ub` 预先建好 `[0..63]`，所有行、所有块复用；
- `vcmp + vsel` 记录"最后一次命中"的位置，`vcmax` 一次把 64 lane 归约成
  标量，避免逐元素比较。

#### 2.1.2 改动 1：index-first，只搬 token_index

旧实现把 `(token_index, logprobs)` 当成一对全搬（8 B/元素）；实际上扫描阶段
只需要 `token_index`（4 B/元素），`logprobs` 只在命中列取一个标量。
**MTE2 流量直接减半**，这是多波（多块/多核）场景的主收益。

`ops-tilelang/src/cann_ops_tilelang/sampling/prompt_logprobs_kernel.py:69`

```python
if row_base + rows_per_block <= num_tokens and topk_cnt % 8 == 0:
    T.copy(token_index[row_base, 0], token_index_ub)       # 只搬 4 B/元素
else:
    for row_offset in T.serial(valid_rows):
        row = row_base + row_offset
        T.copy(token_index[row, :], token_index_ub[row_offset, :topk_cnt])
...
T.copy(prompt_tokens[row_base : row_base + rows_per_block], prompt_tokens_ub)
```

`logprobs` 不在 MTE2 的批量搬运里，只在命中后按 `logprobs[row, match_col]`
取一个元素（见 2.1.4 的 SIMT gather）。

#### 2.1.3 改动 2：单 kernel、SIMT 风格 grid 通吃单波/多波

```python
with T.Kernel(T.min(T.ceildiv(num_tokens, rows_per_block), num_cores)) as core_id:
    ...
    total_blocks = T.ceildiv(num_tokens, rows_per_block)
    blocks_per_core = T.ceildiv(total_blocks, T.min(total_blocks, num_cores))
    block_begin = core_id * blocks_per_core
    block_end = T.min(block_begin + blocks_per_core, total_blocks)
    for block_id in T.serial(block_begin, block_end):
        ...
```

- **单波**（块数 ≤ 核数）：`T.Kernel(块数)`，硬件自动一核一块；
- **多波**（块数 > 核数）：`T.Kernel(核数)`，每核领一段连续块区间；
- 不再需要"单波一个 kernel、多波另一个 kernel"的 host 侧分流；任意 `N/K`
  形状都在 kernel 内处理（`K%64` 余数列走标量尾巴、小 `N` 走守卫式
  prompt 拷贝）。

PR 实测机是 64 核；本仓实现里 `num_cores` 来自
`get_num_vector_cores()`。

> 可以把它看作 persistent 的手写版本：单波时 block 数 = 核数，多波时每核
> 处理一段连续块。对这类轻量 kernel，手写 grid 比 `T.Persistent` 更直接，
> 也避免了单波/多波两套 host 侧分流。

#### 2.1.4 改动 3：标量段 SimtVF 化

原实现有两段串行标量循环（尾列比较、逐行 gather）。改成两个 `T.SimtVF`：

```python
with T.SimtVF(threads=rows_per_block):
    row_offset = T.get_thread_binding()
    if row_offset < valid_rows:
        for col in T.serial(topk_cnt % vector_length):
            tc = tail_base + col
            if token_index_ub[row_offset, tc] == prompt_tokens_ub[row_offset]:
                match_ub[row_offset] = T.max(match_ub[row_offset], T.cast(tc, 'float32'))
        row = row_base + row_offset
        match_col = T.cast(match_ub[row_offset], 'int32')
        if match_col >= 0:
            output_ub[row_offset, 0] = logprobs[row, match_col]   # 数据相关取数
        else:
            output_ub[row_offset, 0] = float('-inf')
```

- 尾巴段：每线程一行扫 `K%64` 个余数列；`K%64==0` 时编译期消除；
- gather 段：每线程一行直接读 GM 选值，替换"比较 + 分支 + 每行一次 4 B
  MTE2 拷贝"的串行循环；
- PR 实测：多波场景这一项带来 **−8.3% / −3.9%**（12.0→11.0、
  30.6→29.4 µs）。

#### 2.1.5 改动 4：批量 prompt 拷贝 + 行数分档 + UB 32 B 对齐

```python
def _rows_per_block(topk_cnt: int) -> int:
    ub_cols = max(8, (topk_cnt + 7) // 8 * 8)
    cap = 12 if topk_cnt <= 2048 else 6
    for rows in range(cap, 0, -1):
        ub_bytes = 4 * rows * ub_cols + 2 * _align32(4 * rows) + 32 * rows + 256
        if ub_bytes <= _UB_SIZE_950DT:
            return rows
    raise AssertionError(...)
```

- 逐行小拷贝合并为每块一次批量 prompt 拷贝；
- 块行数按 K 分档：`K ≤ 2048` 上限 12 行、`K > 2048` 上限 6 行，UB 放不下
  时再向下收缩；平衡单波并行度与多波块开销；
- `token_index` 的 UB 行跨距补齐到 8 列（int32 = 32 B），满足 MTE 对齐约束。

#### 2.1.6 实测（PR #99，Ascend 950DT）

| Shape（N × K） | 优化前 | 优化后 | 提升 | PR 原表 Ratio |
|---|---:|---:|---:|---:|
| 256 × 1024 | 4.2 µs | **3.7 µs** | −12% | 1.06× |
| 4096 × 1024 | 17.9 µs | **11.0 µs** | **−39%** | 1.03× |
| 256 × 4096 | 6.4 µs | **5.5 µs** | −14% | 1.08× |
| 4096 × 4096 | 51.9 µs | **29.4 µs** | **−43%** | 1.04× |

> `Ratio` 列按 PR 原表保留，口径以 PR 为准；它**不是** before/after 的加速比
> （加速比看"提升"列：17.9/11.0≈1.63×、51.9/29.4≈1.77×）。四项 benchmark
> 均在阈值内（≤15%），无回退；132 项测试全部通过，含 120 项泛化用例
> （奇数 K、stride、missing/partial、尾块）。

**分工理由**：

| 部分 | 选择 | 理由 |
|---|---|---|
| topk 主体 | SIMD | 长度是 64 的倍数，`vcmp/vsel/vcmax` 一条指令覆盖 64 lane |
| 尾部 ≤63 | SIMT | 为 63 个元素开一个 SIMD mask 不划算；SIMT 一行一线程，天然处理不等长 |
| `logprobs[row, col]` | SIMT | 地址依赖比较结果，无法向量化 |
| `ramp_ub` | 预处理一次 | 所有行、所有块复用，避免重复生成 `[0..63]` |
| prompt/token_index 搬运 | 批量 DMA | 一次一块，避免逐行小 DMA |

### 2.2 对照实验：SIMD+SimtVF vs SIMD+串行标量

> 这一节回答一个具体问题：**同一份 kernel，只把尾部/gather 从串行标量换成
> `T.SimtVF`，到底快多少？** 代码、脚本、数据都在本仓库。

#### 2.2.1 只改这一段

**基线：SIMD 主体 + 串行标量尾/gather（没有 SimtVF）**

```python
for row_offset in T.serial(valid_rows):
    for col in T.serial(topk_cnt % vector_length):
        tc = tail_base + col
        if token_index_ub[row_offset, tc] == prompt_tokens_ub[row_offset]:
            match_ub[row_offset] = T.max(match_ub[row_offset], T.cast(tc, 'float32'))
    row = row_base + row_offset
    match_col = T.cast(match_ub[row_offset], 'int32')
    if match_col >= 0:
        output_ub[row_offset, 0] = logprobs[row, match_col]
    else:
        output_ub[row_offset, 0] = float('-inf')
```

**混合：SIMD 主体 + `T.SimtVF` 尾/gather（一行一线程）**

```python
with T.SimtVF(threads=rows_per_block):
    row_offset = T.get_thread_binding()
    if row_offset < valid_rows:
        for col in T.serial(topk_cnt % vector_length):
            tc = tail_base + col
            if token_index_ub[row_offset, tc] == prompt_tokens_ub[row_offset]:
                match_ub[row_offset] = T.max(match_ub[row_offset], T.cast(tc, 'float32'))
        row = row_base + row_offset
        match_col = T.cast(match_ub[row_offset], 'int32')
        if match_col >= 0:
            output_ub[row_offset, 0] = logprobs[row, match_col]
        else:
            output_ub[row_offset, 0] = float('-inf')
```

除了这 10 来行，index-first 搬运、SIMD 扫描、tile 大小、grid 完全相同。

#### 2.2.2 实测（Ascend 950DT，同窗口交替 3 轮取中位数）

| N | K | SIMD+串行标量 | SIMD+SimtVF | 时间降幅 | 加速比 |
|---:|---:|---:|---:|---:|---:|
| 4096 | 1024 | 17.57 µs | **8.01 µs** | **−54.4%** | **2.19×** |
| 4096 | 4096 | 35.35 µs | **24.58 µs** | **−30.5%** | **1.44×** |

条件：Ascend 950DT，56 AIV，msprof 后端，`warmup=10, repeat=20`，
两个变体交替测量；输出逐位相等（`torch.equal=True`），无 NaN。
K=1024 两次复测都约 2.2×；K=4096 第二次复测为 34.73 → 26.06 µs（1.33×），
两次区间 **1.33–1.44×**（共享设备约 5% 漂移）。
复现：

```bash
cd /home/y00936642/ops-tilelang
python -u /home/y00936642/vllm_learning/1216didi_tilelang_training/tools/prompt_hybrid_bench.py \
  --n 4096 --k 1024,4096
```

#### 2.2.3 为什么混合更快

- SIMD 扫描部分两边完全一样，省不下时间；
- 基线里每一行的尾部比较和 `logprobs[row, match_col]` gather 是**串行**的：
  一行做完再做下一行；
- `T.SimtVF(threads=rows_per_block)` 把每行映射到一个线程，行与行之间并行，
  把这段标量延迟藏起来；
- K 越小，标量 gather 在整块时间里占比越大，所以 K=1024 的收益（2.19×）
  比 K=4096（1.44×）更明显。

#### 2.2.4 如果强制纯 SIMD：整行读 + mask select

同一算子、同一 shape，再做一个**没有 SimtVF、也没有串行标量 gather**的
纯 SIMD 版本：把整行 `logprobs` 读进 UB，用 SIMD 比较+选择取出
`match_col` 位置的值。

```python
for row_offset in T.serial(valid_rows):
    row = row_base + row_offset
    match_col = T.cast(match_ub[row_offset], 'int32')
    if match_col >= 0:
        T.copy(logprobs[row, 0:topk_cnt], val_ub)      # 整行读入 UB
        with T.SimdVF():
            mask = T.simd.pset(32)
            target = T.simd.vdup(match_col, T.int32, mask)
            acc = T.simd.alloc_var(T.float32)
            acc = T.simd.vdup(0.0, T.float32, mask)
            for c in T.serial(topk_cnt // vector_length):
                vals = T.simd.vld(val_ub[c * vector_length])
                pos = T.simd.vci(c * vector_length, T.int32)
                eq = T.simd.vcmp(pos, target, mask, op='eq')
                acc = T.simd.vadd(
                    acc,
                    T.simd.vsel(vals, T.simd.vdup(0.0, T.float32, mask), eq),
                    mask,
                )
            T.simd.vsts(output_ub[row_offset, 0],
                        T.simd.vcadd(acc, mask), mask, dist='ONEPT_B32')
```

实测（N=4096，K=4096，同窗口）：

| 版本 | do_bench | msprof 单次 | trace 特征 |
|---|---:|---:|---|
| 纯 SIMD（整行读 + mask select） | **75.55 µs** | 81.68 µs | 0 Warp；VECTOR 910 / MTE2 790 |
| SIMD+SimtVF 混合 | **23.88 µs** | 40.08 µs | Warp/SIMT 事件 106 个 |

纯 SIMD 慢 **3.16×**。原因：

- 为了避开数据相关标量 gather，它必须把每行 K×4 B 的 `logprobs` 整行搬进
  UB（K=4096 时每行 16 KiB），MTE2 流量暴涨；
- 还要对每个 64-lane chunk 做一次 compare/select，VECTOR 事件从 130 涨到 910；
- trace 里确实没有 Warp，但省下的 SIMT 并行被"整行读 + 全量比较"吃回去了。

**结论**：这个算子的 gather 是数据相关标量地址，纯 SIMD 可以写，但不划算；
用 `T.SimtVF` 让每行一个线程做标量 gather，才是同功能下更优的实现。
trace 文件见 `assets/data/prompt_logprobs_pure_simd_trace/` 与
`assets/data/prompt_logprobs_hybrid_trace/`。

#### 2.2.5 口径说明

- 2.2.2 的基线是"SIMD 主体 + 串行标量尾/gather"，**不是 100% SIMD**；
  2.2.4 才是真正的纯 SIMD 同功能版本。
- 这个算子的 gather 是数据相关的标量地址，纯 SIMD 要么退化成标量，
  要么把整行 `logprobs` 读进来做 mask select（流量更大）。所以问题不是
  "SIMD 还是 SIMT"，而是"这段不规则工作串行做、纯 SIMD 做、还是 SIMT 并行做"。
- PR #99 自己的 SimtVF 改动在同 harness 下是 −8.3% / −3.9%
  （12.0→11.0、30.6→29.4 µs）；本节的基线更"纯串行"，所以收益更大。
  三组数据来自不同基线，**不要跨实验比较百分比**。

---

## 3. 混合模式二：计算与搬运分工

### 3.1 KV cache：SIMD 量化打包，SIMT 散射

`ops-tilelang/src/cann_ops_tilelang/attention/cache_kernel.py:153` 的一个 tile 内：

1. **SIMD**：求 per-32 amax、算 scale、把 bf16 量化为 FP8 并打包（`PK4_B32`）；
2. **SIMT**：按 `slot_mapping` 把打包后的 64-bit 字散射到 paged cache 的
   随机位置。

```python
# 计算区：SIMD（节选）
with T.SimdVF():
    ...
    values_bf16 = S.vld(kv_ub[row, group * vec_size], dist='UNPK_B16')
    sf_inv = S.vld(amax_per32_ub[row * num_groups + group], dist='BRC_B16')
    values = S.vcvt(S.vmul(values_bf16, sf_inv, bf16_all), T.float32, ...)
    quantized = S.vcvt(values, T.float8_e4m3fn, mask=fp8_all)
    S.vsts(kv_fp8_ub[row, group * vec_size], quantized, fp8_all, dist='PK4_B32')

# 搬运区：SIMT（节选）
with T.SimtVF(threads=block_m * store_lanes_per_row):
    store_thread = T.get_thread_binding()
    store_row = store_thread // store_lanes_per_row
    store_lane = store_thread - store_row * store_lanes_per_row
    if full_tiles or store_row < valid_rows:
        slot = T.int32(slot_ub[store_row])
        ...
        for store_round in T.unroll(T.ceildiv(value_qwords, store_lanes_per_row), explicit=True):
            store_word = store_lane + store_round * store_lanes_per_row
            if store_word < value_qwords:
                kv_cache_block_u64[cache_block, value_row_base + store_word] = \
                    kv_u64_ub[store_row, store_word]
```

**为什么这样分**：

- 量化是稠密规则计算，SIMD 的 64/128 lane 一次算完；
- 散射的目标地址由 `slot_mapping` 运行期决定，每个 slot 落到不同 cache
  block，SIMD 的规则 lane 映射不适用；SIMT 让 `threads = block_m ×
  store_lanes_per_row`，每线程负责一个字，地址计算和边界判断都是标量，
  写失败/跳过的控制流也简单。

### 3.2 SwiGLU：SIMD 做主体，SIMT 写短行 SF + 原子加

`quant/swiglu_forward_kernel.py:397` 的 fused 版本里，主体（SwiGLU + 量化）是
SIMD；但每个 token 的 scale factor 行很短（`num_groups` 个元素，32 或 128
量级），如果走 DMA，会是一个小于 32 B、跨步的 MTE 传输。代码选择用 SIMT
逐元素写：

```python
# A single token produces a short SF row. Scalar stores avoid
# issuing an unaligned, sub-32-byte strided MTE transfer.
with T.SimtVF(threads=num_groups):
    group = T.get_thread_binding()
    if is_col_major_sf:
        if is_packed_sf:
            out_sf[group // 2, token_id * 2 + group % 2] = sf_linear_ub[group]
        else:
            out_sf[group, token_id] = sf_linear_ub[group]
    else:
        out_sf[token_id, group] = sf_linear_ub[group]
T.copy(out_ub[:hidden], out[token_id, 0:hidden])
```

同一 kernel 收尾的 clamp 计数，也是 SIMD 归约后交给 1 个线程做原子加：

```python
with T.SimdVF():
    for i in T.unroll(3, explicit=True):
        S.vsts(acc_ub[i], S.vcvt(S.vcadd(S.vld(pacc_ub[i, 0])), T.int32), dist='ONEPT_B32')
with T.SimtVF(threads=1):
    for i in T.serial(4):
        T.atomic_add(clamped_count[i], T.int64(acc_ub[i]))
```

**分工理由**：小数据量的不规则输出（短行、跨步、原子）用 SIMT 的标量
语义最省事；把主体留在 SIMD，避免为了尾巴牺牲整个 kernel 的向量效率。

---

## 4. 混合模式三：运行期选路

### 4.1 RoPE：满足条件走 SIMD 快路径，否则整体 SIMT

`ops-tilelang/src/cann_ops_tilelang/attention/rope_kernel.py:37`

```python
supported_simd_dtype = dtype in ('bfloat16', 'float32')
simd_half_aligned = half_d * dtype_bytes % 32 == 0
use_simd_fast_path = (supported_simd_dtype and half_d <= 64
                      and not interleaved and simd_half_aligned)
simd_mask_pattern = 'PAT_ALL' if half_d >= 64 else f'PAT_VL{half_d}'
...
num_stages = 4 if use_simd_fast_path else 1
```

- SIMD 路径要求：bf16/fp32、`half_d <= 64`、非 interleaved、32 B 对齐。
  满足时把 head 循环 `T.unroll(..., explicit=True)` 展开，cos/sin 只加载
  一次，并开 4 级流水；
- 任一条不满足，整体退回 SIMT 通用路径（`T.SimtVF(threads=...)` +
  `T.Parallel(heads_per_tile, half_d)`），保证功能覆盖。

**为什么不在 SIMT 路径里也混 SIMD**：这里的输入形态（interleaved、任意
`half_d`、fp16）会让 SIMD 的 mask/打包逻辑变得复杂；整体选一条路径比
"每条路径都混一点"更好维护。**混合编程不是目的，按形态选路才是。**

### 4.2 编译期选路 vs 运行期选路

- rope 的 `use_simd_fast_path` 是**编译期常量**（dtype/head_size/rotary_dim
  都参与编译），所以两条路径各自生成一个 kernel；
- prompt_logprobs 的 SIMD+SIMT 是**同一个 kernel 内的两段**；
- cache 的 SIMD/SIMT 也是同一 kernel 内两段；
- vecadd / FP8 样例是**两个独立 kernel**，用 `--mode simd/simt` 切换。

选择原则：

| 场景 | 推荐 |
|---|---|
| 两条路径的数据流差异大、都要长期维护 | 编译期选路，各生成一个 kernel |
| 主体与尾部的数据在同一 tile、依赖紧 | 同一 kernel 内分段（prompt_logprobs） |
| 计算与散射是流水上下游 | 同一 kernel 内分工（cache） |
| 只是对比/教学 | 两个 kernel，变量唯一 |

---

## 5. 选择表：什么时候用哪种

| 特征 | SIMD | SIMT | 混合 |
|---|---|---|---|
| 稠密、长度固定、是 64/128 的倍数 | ✅ 首选 | 可用但慢 | — |
| 行宽/长度不规则，有 1~63 元素尾巴 | mask 可用但浪费 | ✅ 首选 | ✅ 主体 SIMD + 尾部 SIMT |
| 数据相关 gather/scatter | 不擅长 | ✅ 首选 | ✅ 计算 SIMD + 散射 SIMT |
| 短行（< 32 B）、跨步输出 | 不划算 | ✅ 标量写 | ✅ |
| 复杂分支/早退 | 困难 | ✅ 自然 | — |
| 需要精确控制指令/rounding/mask | ✅ 唯一选择 | 受限 | — |
| 需要跨 lane 归约 | `vcadd/vcmax/vcgmax` 一次完成 | `T.reduce_*` / reducer | — |

---

## 6. 常见坑

1. **把 `aiv_vec_ratio` 当成 SIMD 指标**：SIMT 的 vector 时间计入
   `aiv_vec_simt_vf_ratio`；两个字段都看，再下结论。
2. **SIMT 线程数拍脑袋**：`threads=1024` 对 1024×1024 的 tile 合适，但对
   只有几行的算子会浪费；prompt_logprobs 用 `threads=rows_per_block`
   （每行一个线程），cache 用 `block_m × store_lanes_per_row`（每线程一个
   存储字），都是按数据形态定的。
3. **SIMD mask 写错**：`pset(32)` 是 64 个 fp32 lane；bf16 用 `pset(16)`
   才是 128 lane。`PAT_VL8/PAT_VL64` 是部分 lane 模式，尾块要配合
   `update_mask` 或 `vsel`。
4. **SIMD 循环不展开**：小循环（如 `heads_per_tile`、`num_groups`）用
   `T.unroll(..., explicit=True)`，否则每次迭代的标量控制开销会吃掉向量收益。
5. **SIMT 里用 `T.exp` 而不是 `T.simd.vexp`**：SIMT 的 `T.exp` 编译为
   `expf`，每线程一次；如果发现 SIMT 的 vector 时间异常高，先看是不是
   超越函数拖累（sinh 的例子）。
6. **同一 kernel 里两段 VF 之间忘了数据依赖**：TileLang 会在检测到跨线程
   数据冒险时插入 `asc_syncthreads()`，但 SIMD→SIMT 的 UB 可见性仍要
   理解清楚；prompt_logprobs 先 SIMD 写 `match_ub` 再 SIMT 读，就是靠
   编译器插入的同步。
7. **`T.annotate_layout` 只用于 SIMT fragment**：per-token FP8 样例用它把
   `float2` 映射到连续 UB 访问；SIMD 路径不需要。
8. **把减法和指数合成一条指令**：`S.vexpdif(a, b)` 等价于 `exp(a - b)`，
   SwiGLU 的 `l/(1+exp(-l))`（`vexpdif(zeros, val_l)`）和 cross-entropy
   的在线 softmax 重缩放（`vexpdif(run_max, m)`）都用它，既少一条
   `vsub`，又避免中间 `exp(a)` 上溢。

---

## 7. 检查清单

1. 画出一个 tile 的数据流：哪些部分是"稠密规则"、哪些是"尾块/散射/短行"？
2. 你的 SIMD 路径的 lane 宽度是多少？mask pattern 怎么选？尾块怎么处理？
3. 如果 SIMT 版本更慢，先看哪两个指标？（`aiv_vec_simt_vf_ratio` 与
   `aiv_vec_time`，再对照生成的 `expf`/`float2` 代码。）
4. 混合编程时，两段之间的数据依赖由谁保证？会不会缺同步？
5. 选路条件是编译期还是运行期？两条路径都要跑测试吗？
6. 举一个"不该用 SIMD"的例子，并说明理由。
