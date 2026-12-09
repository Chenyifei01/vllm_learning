# 01 减少冗余计算与冗余搬运

> 本章目标：建立"先算账、再改代码"的习惯，并用四个真实算子说明——
> 同样的语义，换一种数据流组织，性能可以差 2 倍以上。

## 0. 三把尺子：什么叫"冗余"

| 尺子 | 问法 | 典型浪费 |
|---|---|---|
| **字节尺** | 逻辑上必须搬多少字节？实际搬了多少？ | 中间结果落 GM 再读回；整表清零；对未命中数据做 cast/累加 |
| **指令尺** | 这条语句对最终输出有贡献吗？ | 计数 pass 里写 token 列表；重复算 mask/index；每个 token 做一次二分查找 |
| **同步/启动尺** | 需要栅栏、守卫、额外 kernel 吗？ | 运行期行下标导致的逐行 MTE3 屏障；为了跨核依赖多开一个 kernel |

调优顺序建议：**先量屋顶（同 shape 的纯拷贝/纯写带宽）→ 再用 msprof 看
MTE2/MTE3/VEC 谁饱和 → 最后才选手段**。本章每个案例都给出"改前/改后"的
同场 A/B，而不是孤立的最小值。

---

## 1. 案例 A：embedding_lookup 的"命中/未命中分流"

### 1.1 问题

前向查表：命中 id 搬一行 weight，未命中输出整行 0。朴素写法对每一行都走
同一条路径：要么 copy 一行，要么逐元素填 0。问题在**未命中行**——它们的
唯一工作就是写 0，如果用 SIMT 逐元素填，指令效率低；而且小 batch 时行数
少，流水起不来。

### 1.2 改法

**(a) 未命中行用 SIMD 整寄存器写 0。** 一个 2048-bit 向量寄存器是 256 B：
16-bit 行 = 128 lane，FP32 行 = 64 lane。只要行宽是整数个寄存器，就用
`vdup + vsts` 一次写 256 B，而不是让 128 个线程各写一个元素。

`ops-tilelang/src/cann_ops_tilelang/tensor/embedding_lookup_kernel.py:145`

```python
@T.macro
def _fill_row(ids_ub, row, row_ub, weight, vocab_start, vocab_end, plan):
    """Load a hit row or zero a miss row; the caller owns the store."""
    token_id = T.cast(ids_ub[row], 'int32')
    local_row = token_id - vocab_start
    if (token_id >= vocab_start) and (token_id < vocab_end):
        T.copy(weight[T.min(T.max(local_row, 0), plan.shard_rows - 1), :],
               row_ub[row, :])
    elif plan.use_simd_zero:
        with T.SimdVF():
            zero = S.vdup(0.0, plan.dtype)
            for vector in range(plan.hidden_size // plan.zero_lanes):
                S.vsts(row_ub[row, vector * plan.zero_lanes], zero)
    else:
        with T.SimtVF(threads=128):
            for column in T.Parallel(plan.hidden_size):
                row_ub[row, column] = T.cast(0, plan.dtype)
```

`use_simd_zero = hidden_size % zero_lanes == 0`，不对齐时自动退回 SIMT，
保证正确性。

**(b) 按行宽选 tile 行数与版本数。** 行宽越大，一行越占 UB，tile 行数就得
越小；版本数则决定行流水深度。这是扫参得到的经验表：

`embedding_lookup_kernel.py:44`

```python
def _initial_tile(row_bytes, ids_element_size):
    """Swept tile shape for the row class; the caller shrinks it to fit."""
    # Swept on Ascend 950: 4 rows / 3 versions at >= 12 KiB, 12/2 for 4-12 KiB,
    # 8/4 below. Unaligned rows fall back to one row at a time.
    if row_bytes % _UB_ALIGN_BYTES != 0:
        return 1, 2
    if row_bytes >= _ROW_CLASS_LARGE_BYTES:      # >= 12 KiB
        return 4, 3
    if row_bytes >= _ROW_CLASS_MID_BYTES:        # 4 ~ 12 KiB
        return (12 if _fits(12, 2, row_bytes, ids_element_size) else 8), 2
    return 8, 4
```

**(c) 行流水 + 整 tile 搬出。** 每个 tile 先搬 ids，再逐行填 `row_ub`，
最后一次性 `T.copy(row_ub, output[tile])`；行循环本身用 `T.Pipelined`
开 `plan.versions` 份缓冲。grid 填满时走 block store，尾部零头单独处理：

`embedding_lookup_kernel.py:251`

```python
with T.Kernel(plan.num_cores) as core_id:
    ids_ub = T.alloc_shared((plan.tile_rows,), ids_dtype)
    row_ub = T.alloc_shared((plan.tile_rows, hidden_size), dtype)
    T.annotate_buffer_versions({row_ub: plan.versions})
    if plan.block_store:
        for tile in T.Persistent([plan.full_tiles], plan.num_cores, core_id,
                                 group_size=1, num_stages=2,
                                 annotations={'enable_offset': True}):
            row_start = tile * plan.tile_rows
            T.copy(ids[row_start : row_start + plan.tile_rows], ids_ub)
            _fill_tile(ids_ub, row_ub, weight, vocab_start, vocab_end, plan)
            T.copy(row_ub, output[row_start : row_start + plan.tile_rows, :])
        if plan.tail_rows > 0:
            _store_tail_row(...)   # <= tile_rows-1 行零头，一行一核
    else:
        ...                        # 小 batch：逐行 store，带尾块守卫
```

### 1.3 效果

| 改动 | 同场 A/B | 收益 |
|---|---|---|
| 未命中行改用 SIMD 清零（全 miss，nt=2048，H=7168，TP=8） | 1.87 → **0.17 µs** | 约 11× |
| 同上（12.5% 命中，nt=2048，H=7168，TP=8） | 12.15 → **11.89 µs** | −2.2% |
| 同上（nt=8192，H=4096，TP=8） | 30.23 → **29.09 µs** | −3.8% |
| 4–12 KiB 行改用 12 行 tile（nt=8192，H=4096，TP=8） | 29.4 → **29.0 µs** | −1.4% |
| 最终带宽（nt=32768，H=7168） | **3051 GB/s** | 同形 D2D copy 屋顶 3002 GB/s |

数据来源：`ops-tilelang` 提交 `5141e54`、`9d7f793` 的 commit message（2026-11）。

### 1.4 经验

- **先分 phase，再优化 phase**：未命中清零和命中搬运是两种完全不同的
  数据流，混在一条逐元素路径里，两边都不讨好。
- **SIMD 清零只在行宽对齐时启用**，不对齐就退回 SIMT；不要为了"统一"
  牺牲正确性。
- **达到屋顶就停手**：3051 GB/s 已经高于同形 D2D copy 的 3002 GB/s，
  剩余空间在测量噪声内，继续抠指令没有意义。
- **只搬必要的那一半**：prompt_logprobs 旧实现把 `(token_index, logprobs)`
  当一对全搬（8 B/元素），但扫描阶段只需要 `token_index`（4 B/元素）；
  index-first 后 MTE2 流量减半，4096×4096 从 51.9 → 29.4 µs（−43%，
  02 章 PR #99）。

---

## 2. 案例 B：embedding_grad_reduce 的"三刀"

反向 scatter-add：`Out[index[j]] += grad[j]`，同一行可能被多个 token 命中，
输出表必须写满（未命中行写 0）。代码快照：
`ops-tilelang@443d22e src/cann_ops_tilelang/tensor/embedding_grad_reduce_kernel.py`。

### 2.1 第一刀：单次命中行直写，绕开 fp32 累加器

**冗余在哪**：为了统一处理"重复 id 的 fp32 累加"，朴素实现把所有命中行都
搬进 fp32 workspace，最后再读回、cast、写输出。但绝大多数行只命中一次，
而 `bf16/fp16 → fp32 → bf16/fp16` 是恒等映射——这趟往返纯属浪费。

**改法**：先扫一遍 ids 统计每行命中次数；命中一次的行在首现时直接
`GM → UB → GM`：

`embedding_grad_reduce_kernel.py:386`

```python
@T.macro
def _store_single_rows(ub, args, plan):
    # A row hit exactly once contributes exactly this one grad row, and
    # bf16/fp16 -> fp32 -> bf16/fp16 is the identity, so the fp32 accumulator is
    # a pure detour: copy the row through one UB buffer.
    for i in T.Pipelined(ub.pos[_POS_SINGLE], num_stages=plan.src_versions):
        T.assume_no_conflict(args.output)
        T.assume(ub.plain_tok[i] >= 0 and ub.plain_tok[i] < args.n)
        T.assume(ub.plain_row[i] >= 0 and ub.plain_row[i] < plan.num_rows)
        T.copy(args.grad_out[ub.plain_tok[i], :], ub.src)
        T.copy(ub.src, args.output[ub.plain_row[i], :])
```

注意两行 `T.assume`/`T.assume_no_conflict`：行下标是运行期值，调度器默认
会为每次写插入一条 MTE3 全屏障并保留边界守卫。告诉它"这些写互不别名、
下标在范围内"之后，生成源码里的逐行屏障和守卫都是 0。

**效果**（同场 A/B）：

| 场景 | 改前 | 改后 | 收益 |
|---|---:|---:|---:|
| 全表 nt=32768，H=7168，bf16 | 1183.5 µs | **993.7 µs** | −16% |
| TP=8 分片，nt=32768，H=7168 | 175.9 µs | **149.8 µs** | −15% |
| TP=8 分片，nt=8192，H=4096 | 65.5 µs | **54.4 µs** | −17% |
| VEC pipe 占比（全表） | 53.9% | **14.1%** | 计算不再是瓶颈 |

### 2.2 第二刀：只清零"没人碰过"的行

**冗余在哪**：输出表要求未命中行是 0。朴素做法是先把整表写 0，再 scatter。
但命中行的第一次写已经完成了初始化，先清零纯属重复写。

**改法**：用 `first_idx[row] < 0` 判断该行是否从未被命中，只对这些行写 0：

`embedding_grad_reduce_kernel.py:457`

```python
@T.macro
def _zero_untouched_rows(ub, args, row_lo, rows, plan):
    # The zero stores are pure MTE3 work, so the per-row barrier the scheduler
    # inserts for the runtime row index would only serialise them.
    for local in T.serial(rows):
        T.assume_no_conflict(args.output)
        if ub.first_idx[local] < 0:
            T.copy(ub.zero_row, args.output[row_lo + local, :])
```

**效果**：全表零写 3.7 GB → 2.88 GB；1625.5 → **1383.3 µs**（−15%）；
TP=8 221.1 → 191.1 µs；H=4096 99.3 → 91.0 µs（提交 `03eb9e1`）。

### 2.3 第三刀：计数 pass 不写 token 列表

**冗余在哪**：算法需要先扫一遍 ids 统计每行命中次数，再扫第二遍做 scatter。
两遍共用一个 SIMD 压实宏，但计数 pass 只需要**行号**，不需要 token 号；
它却跟着写了一遍 `tok_list`。

**改法**：给 `_compact_chunk` 加 `count_only` 开关，跳过 token 列表的
`vscatter`：

`embedding_grad_reduce_kernel.py:284`

```python
@T.macro
def _compact_chunk(ub, args, lo, hi, blk, plan, count_only: bool = False):
    """Stream one id chunk in, keep the hits inside [lo, hi) and compact them.

    ``count_only`` skips the ``tok_list`` store: the count pass only reads the row
    ids, so the token scatter would be dead work there. ...
    """
    _load_ids(args, ub.id_src, ub.id_blk, blk, plan)
    with T.SimdVF():
        ...
        for c in range(plan.id_chunk // _LANES):
            ids = S.vld(ub.id_blk[c * _LANES])
            tok = S.vci(...)
            mask = ...                       # 区间 + padding + 尾块
            prefix = S.vusqz(mask, 'int32')  # 一条硬件前缀计数
            slot = S.vsel(S.vadd(prefix, base, full), zero, mask)
            if not count_only:               # <-- 省掉这次 scatter
                S.vscatter(T.reinterpret(tok, 'uint32x64'), ub.tok_list[0], ...)
            S.vscatter(T.reinterpret(S.vadd(ids, neg_start, full), 'uint32x64'),
                       ub.row_list[0], ...)
            ...
```

**效果**：同场 A/B 997.76 → **950.91 µs**（−4.70%），每核 `hit_cnt` 与最终
输出逐位不变（提交 `443d22e`）。

### 2.4 汇总：每一行都是独立的受控对比

| 改动 | 同场 A/B | 收益 | 备注 |
|---|---|---|---|
| 单次命中行直写 + 结构整理 | 1183.5 → 993.7 µs | −16% | VEC 53.9% → 14.1% |
| 只清零未命中行 | 1625.5 → 1383.3 µs | −15% | 全表零写 3.7 → 2.88 GB |
| 计数 pass 跳过 token scatter | 997.76 → 950.91 µs | −4.70% | 输出逐位一致 |
| 复用 fp32 输出作累加 workspace | 峰值内存 7.8 → 4.3 GB | — | fp32 输入时省掉回读 + cast |
| 两拍读前瞻（P3） | 比基线**慢 4.97%** | 回退 | 显式前瞻挤占源版本深度 |
| 最终 vs CANN `EmbeddingDenseGradV2` | 951 vs 2208 µs | 约 2.3× | 同 shape，本地归档 |

> **不要把这些百分比乘起来**。它们来自不同轮次/不同基线的同场 A/B；
> 例如"只清零未命中行"那一行的基线 1625.5 µs 早于"单次命中直写"，
> 两条收益不能叠加。正确做法是每次只改一个变量，在同一窗口重采基线。

### 2.5 经验

- **输出必须写满 ≠ 必须整表清零**：行所有权让每个核知道自己写过哪些行，
  未命中行才需要 0。
- **"统一路径"经常是性能陷阱**：单次命中与重复命中的成本结构完全不同，
  在分类时拆开（行内原地分区成 single/repeat/atom 三张列表），三条循环
  各自无分支。
- **死代码要主动删**：计数 pass 的 token scatter 不影响结果，但每次调用都
  在付钱。
- **编译器提示是双刃剑**：`T.assume_no_conflict`/`T.assume` 在这里去掉了
  逐行屏障和守卫，但前提是你能证明不别名、不越界；证明错了就是未定义行为。

---

## 3. 案例 C：融合——把中间结果留在片上

融合的收益要按**省掉的 GM 字节数**算，而不是按"少了几个 kernel"算。
下面四个例子覆盖 UB 级融合、L1 级融合和"标量尾巴"融合。

### 3.1 SwiGLU + per-token 量化：一次读入，直接出 FP8/FP4

非融合链路是两步：

```text
x (2H, bf16) --SwiGLU--> value (H, bf16) --quant--> out (H, fp8) + sf
                 ↑ 写 H×2 B          ↑ 读 H×2 B
```

中间 `value` 要写一次 GM、读一次 GM，共 **4H 字节/token** 的额外流量
（H 是 hidden 元素数，bf16 每个元素 2 B：写 H×2 B + 读 H×2 B）。
融合后 `value` 只存在于 UB：

`ops-tilelang/src/cann_ops_tilelang/quant/swiglu_forward_kernel.py:236`

```python
for pid in T.Persistent([num_expanded_tokens], num_cores, core_id,
                        group_size=1, num_stages=num_stages):
    ...
    T.copy(x[token_id, 0], xl_ub)        # 左半
    T.copy(x[token_id, hidden], xr_ub)   # 右半
    with T.SimdVF():
        for vector in T.serial(num_vecs):
            val_l = ...                  # silu 输入
            val_r = ...                  # up 输入
            sig = ...                    # sigmoid(l) = 1 / (1 + exp(-l))
            val = S.vmul(sig, val_r)     # silu(l) * up
            if with_weight:
                S.vsts(value_ub[col], S.vmuls(val, weight))
            else:
                S.vsts(value_ub[col], val)
    # 紧接同一 kernel：求 amax -> scale -> 量化 -> 打包写出
    ...
    T.copy(out_ub[:hidden], out[token_id, 0:hidden])
```

**理论节省**（H=7168，32768 token，bf16 中间态）：

```text
4 × 7168 B/token × 32768 token = 939,524,096 B ≈ 0.94 GB / 次调用
按 2.5 TB/s 估 ≈ 0.38 ms；按 3.0 TB/s 估 ≈ 0.31 ms
```

（这是流量模型，不是实测；融合还省掉一次 kernel 启动和中间张量分配。）

### 3.2 per_token_cast_and_cast_back：量化 + 反量化原地融合

语义是"把 x 按 per-token scale 量化到 FP8/FP4，再反量化回原 dtype，原地
写回"。非融合要落一次 FP8 中间态；融合后整条链路在一个 kernel 内完成：

`ops-tilelang/src/cann_ops_tilelang/quant/per_token_cast_and_cast_back_kernel.py:582`

```python
with T.Kernel(n_cores) as core_id:
    x_ub = T.alloc_shared((block_m, align(block_k, 128)), dtype)
    ...
    T.annotate_buffer_versions(
        {x_ub: num_stages, amax_ub: num_stages, sf_ub: num_stages,
         sf_inv_ub: num_stages, out_ub: num_stages}
    )
    for pid_token, pid_hidden in T.Persistent(
        [T.ceildiv(num_tokens, block_m), hidden // block_k],
        n_cores, core_id, group_size=1, num_stages=num_stages,
        annotations={'enable_offset': True},
    ):
        T.copy(x[token_base : token_base + block_m, hidden_base : hidden_base + block_k],
               x_ub[:block_m, :block_k], l2_cache_ctrl='NOTALLOC_KEEP')
        collect_amax(x_ub, amax_ub)
        compute_sf(amax_ub, sf_ub, sf_inv_ub)
        cast_and_cast_back_tile(x_ub, sf_ub, sf_inv_ub, out_ub)
        T.copy(out_ub[:block_m, :block_k],
               x[token_base : token_base + block_m, hidden_base : hidden_base + block_k],
               l2_cache_ctrl='NOTALLOC_KEEP')
```

bf16 输入时（H 为 hidden 元素数），融合版每 token 搬
`2H(读) + 2H(写) = 4H`，非融合版为 `2H + H + H + 2H = 6H`，
**省 1/3 的字节**。H=7168、32768 token 时约
0.47 GB/次（理论值）。

### 3.3 Muon：整个 Newton-Schulz 迭代常驻 L1

`ops-tilelang/src/cann_ops_tilelang/optim/muon_update_kernel.py` 的模块
docstring 把设计说得很清楚：

```text
One operator call is one kernel launch and one fused pass over each matrix, in
the spirit of a flash-attention kernel: the iterate stays on chip (L1) for the
whole Newton-Schulz schedule and no intermediate matrix is written to GM.

Per block (one matrix):
1. Momentum and direction ...
2. Frobenius normalization: ... the two per-core partial sums are merged on chip.
   Each core drops its partial into a single element of a zero (32, 32) tile and
   a seeded GEMM against a ones tile broadcasts the sum of both to every element
   of the result ...
3. Newton-Schulz: A = X X^T ... S = a*I + b*A + c*A^2 ... Y = S @ X ...
4. Write-back: var = var*(1 - lr*wd) - (lr*s)*X ...
```

**效果（结构性）**：

- 1 次 kernel 启动，而不是"动量 + 归一化 + 5 步 NS + 写回"的 10+ 次算子链；
- 迭代矩阵 `X` 常驻 L1，中间矩阵不落 GM；以 `[128, 1024]` bf16 为例，
  每一步至少省 `2 × 256 KiB` 的读写，5 步就是 ≥ 2.5 MiB/矩阵；
- 不分配 FP32 工作区，额外只缓存一个 `[min(m,n), min(m,n)]` 单位阵和
  `[steps, 8]` 系数；
- 跨核 Frobenius 归约用"写一个元素 + ones 矩阵乘广播"在片上完成，
  避免了一次 GM 往返和一次网格同步。

> 仓内没有给 Muon 的独立 A/B 数字；这里引用的是实现设计与其流量含义，
> 讲课时应明确标为"结构性收益"，不要当成实测。

### 3.4 KV cache 写入：量化与散射在同一个 kernel

`attention/cache_kernel.py` 把 per-32/per-64 的 FP8 量化、amax/scale 计算、
FP8 打包和 paged-cache 散射放在一个 kernel：

```python
# SIMD：求 amax、算 scale、量化、打包（节选，省略中间步骤）
with T.SimdVF():
    for row in T.serial(block_m):
        values0, values1 = S.vld2(kv_ub[row, half * 256], dist='DINTLV_B16')
        ...
        # 逐组乘 scale_inv -> fp32 -> FP8，PK4 打包写回
        S.vsts(kv_fp8_ub[row, group * vec_size], quantized, fp8_all, dist='PK4_B32')

# SIMT：按 slot 散射到 paged cache
with T.SimtVF(threads=block_m * store_lanes_per_row):
    store_thread = T.get_thread_binding()
    store_row = store_thread // store_lanes_per_row
    store_lane = store_thread - store_row * store_lanes_per_row
    ...
    for store_round in T.unroll(T.ceildiv(value_qwords, store_lanes_per_row), explicit=True):
        kv_cache_block_u64[cache_block, value_row_base + store_word] = kv_u64_ub[store_row, store_word]
```

如果拆成"量化 kernel + scatter kernel"，FP8 值和 scale 要先写 GM 再读回；
融合后它们只存在于 UB，GM 上只出现最终的 cache 布局。

### 3.5 融合的边界

- **融合不是越多越好**：它把多个阶段的依赖压进一个 kernel，UB/L1 预算变紧，
  流水深度可能被迫下降。先算清"省下的 GM 字节"和"失去的 UB 空间"哪个更值钱。
- **跨核依赖不能用融合硬压**：TileLang Ascend 没有可用的 grid barrier
  （`T.sync_grid` 不 lower）。embedding_grad_reduce 用"行所有权"避免跨核
  同步；schedule_mtp_varlen 则反过来——**每个核重复算一份小表**，把跨核
  依赖变成核内依赖（见 4.3）。
- **中间态必须真的不需要落盘**：如果下游还要用（比如训练里要保存激活），
  融合只是把写 GM 推迟了，并不省字节。

---

## 4. 案例 D：少算、复用与"故意重复"

### 4.1 RoPE：cos/sin 每个 tile 只加载一次，跨 head 复用

`ops-tilelang/src/cann_ops_tilelang/attention/rope_kernel.py:56`

```python
@T.macro
def rotate_simd_block(x0_buffer, x1_buffer, cos_sin_buffer, x0_offset, x1_offset, cos_offset, mask):
    cos_value = T.simd.vld(cos_sin_buffer[cos_offset])
    sin_value = T.simd.vld(cos_sin_buffer[half_d + cos_offset])
    for head in T.unroll(heads_per_tile, explicit=True):
        x0 = T.simd.vld(x0_buffer[head, x0_offset])
        x1 = T.simd.vld(x1_buffer[head, x1_offset])
        ...
        x0_result = T.simd.vsub(T.simd.vmul(x0, cos_value, mask),
                                T.simd.vmul(x1, sin_value, mask), mask)
```

cos/sin 只 `vld` 一次，`heads_per_tile` 个 head 共用；head 循环用
`T.unroll(..., explicit=True)` 展开，避免循环开销，也让编译器能把
cos/sin 保存在寄存器里。

### 4.2 SwiGLU：单调专家游标替代逐 token 二分

MoE 的 SwiGLU 需要知道每个 token 属于哪个专家（`psum_num_tokens_per_expert`
给出每个专家的 token 数）。朴素做法是每个 token 做一次二分/线性查找；
但 token 是按专家连续排列的，所以可以维护一个**单调递增**的游标：

`quant/swiglu_forward_kernel.py:73`

```python
if has_psum:
    # Tokens are walked in increasing order per core, so advance a
    # monotonic expert cursor instead of a per-token binary search.
    while (expert_id < num_experts
           and token_id >= (psum_ub[expert_id] + alignment - 1) // alignment * alignment):
        expert_id += 1
    valid = (expert_id < num_experts) and (token_id < psum_ub[expert_id])
```

总复杂度从 `O(tokens × log experts)` 降到 `O(tokens + experts)`。

同一 kernel 里还有一个小技巧：统计 clamp 次数时，不在每个向量上做跨 lane
归约，而是把比较结果用 `MODE_MERGING` 累加到 3 个 lane 累加器，最后只做
一次 `vcadd`：

```python
acc[0] = S.vadds(acc[0], 1.0, clamped_mask_0, mode='MODE_MERGING')
acc[1] = S.vadds(acc[1], 1.0, clamped_mask_1, mode='MODE_MERGING')
acc[2] = S.vadds(acc[2], 1.0, clamped_mask_2, mode='MODE_MERGING')
...
# 收尾：每个 lane 累加器只跨 lane 归约一次
S.vsts(acc_ub[i], S.vcvt(S.vcadd(S.vld(pacc_ub[i, 0])), T.int32), dist='ONEPT_B32')
```

### 4.3 "故意重复"：用小冗余换掉跨核栅栏

`sampling/schedule_mtp_varlen_kernel.py:140` 的注释值得单独讲：

```python
# Each core creates its own complete rate table.  This deliberately
# duplicates the small cumprod phase to avoid a cross-core barrier.
with T.SimtVF(threads=simt_threads):
    tid = T.get_thread_binding()
    for work_id in T.serial(T.ceildiv(num_seqs, simt_threads)):
        rate_seq_idx = work_id * simt_threads + tid
        if rate_seq_idx < num_seqs:
            acc = 1.0
            prev_idx = remap[rate_seq_idx]
            for j in T.serial(nextn):
                if prev_idx != -1:
                    acc = acc * prev_confidence_rates[prev_idx, j]
                rates_ub[rate_seq_idx * nextn + j] = acc
```

每个核都把完整的累计概率表算到自己的 UB 里；表很小（`num_seqs × nextn`），
重复计算的成本远低于一次跨核同步。**判断标准**：重复的数据量 × 核数
是否小于栅栏/等待的代价。小表重复是赚的，大表重复是亏的。

### 4.4 Cross-entropy：按形状选算法，而不是一套 kernel 打天下

`loss/cross_entropy.py:73` 根据 `n`、`v`、`k`（vocab 分块数）、核数、dtype、
reduction 在多个实现间选路：

```python
route = _whole_row_route(n, v, block, cores, reduction, waves)
if route:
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

实现上分成 `cross_entropy_chunk`、`cross_entropy_row`、`cross_entropy_counted`、
`cross_entropy_reduce`、`cross_entropy_simd` 等模块。**大 vocab + 多行**走
分块统计，**小 batch**走整行 SIMD，**mean** 归约按是否需要计数选择内联/后处理。
这类"算法选路"的收益通常比指令级优化大，但代价是代码复杂度和测试矩阵。

> 选路阈值都在 `loss/impl/cross_entropy_common.py`，调参前先确认当前形状
> 实际走了哪条路（打印/断点 `route`），否则可能优化了一个不执行的 kernel。
>
> 注意：cross-entropy 的归约是"分块统计 + 多轮 reduce"的实现，轮数随行数
> 变化；这与"单算子最多 2 个 kernel、阶段/场景走 kernel 内分支"的交付约束
> 并不一致。讲课时把它当作**按形状选路**的参考，不要照搬多轮 kernel 编排。

---

## 5. 反例：三种"看起来该更快"的改法

### 5.1 更深的读前瞻（P3）

embedding_grad_reduce 试过把 single 循环改成"两拍读前瞻"：`store(i)` 等
`load(i-2)` 的通知，理论上能让下一行的 load 更早发出。生成源码里确实形成了
两拍前瞻，但全表同场 A/B **慢 4.97%**。原因：

- 基线里 `src` 已经有 3–4 个版本，硬件本来就能提前发下一行 load；
- 显式前瞻 + 2 版本环把环变浅，还挤占了 repeat/atom 的源深度；
- 任务书要求的"只给 `src` 设迭代版本模式"被上游拒绝（一个 buffer 有三个
  写者，迭代版本模式要求恰好一个 owner）。

**教训**：流水深度不是越大越好；先看现有版本数是否已经覆盖了延迟。

### 5.2 固定核数单独用

sinh 的 4096² 实验里，单开 persistent（128×256，stages=1）反而从 56.595
慢到 59.470 µs（+5%）：同一块 UB 上第 i+1 个 tile 的 MTE2 必须等第 i 个
tile 的 MTE3（WAR），核内严格串行；同时失去 block-per-tile 的动态负载均衡。
**固定核数要建在多缓冲之上**（详见 03 章）。

### 5.3 只清整表 / 只改 tile 大小

- 整表清零：命中行的第一次写已经初始化，重复写没有收益（2.2 节）。
- 只把 tile 改小：sinh 的 64×256 单缓冲比 128×256 单缓冲还慢 8%，
  因为 DMA 变碎、又没有流水盖住（03 章）。
- 只改 tile 行数（embedding_lookup 8→12 行）：29.4→29.0 µs，只有 1.4%，
  说明这个 shape 的瓶颈不在 tile 数，而在带宽。

---

## 6. 检查清单

讲完本章，学员应能回答：

1. 给你一个算子，如何区分"逻辑字节"和"实际字节"？举出 embedding_grad_reduce
   里两个实际字节大于逻辑字节的例子。
2. 为什么单次命中行可以不经过 fp32 累加器？如果表 dtype 是 fp32 呢？
3. 计数 pass 里哪一步是死代码？删掉它会影响哪些输出？
4. SwiGLU 融合量化省了多少字节/token？如果 `value` 需要保存给反向，还省吗？
5. `T.assume_no_conflict` 删掉的是什么同步？证明不别名需要哪些条件？
6. 什么情况下"故意重复计算"比"跨核同步"更便宜？举一个本仓的例子。
7. 为什么 P3 两拍前瞻会更慢？如果你要重新试，会先检查哪三个量？
