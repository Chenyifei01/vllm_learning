# 07 算法侧优化：换算法，比抠 tile 更值钱

> 本章目标：当瓶颈不在 tile/流水/指令，而在"算法本身做多了"时，怎么识别、
> 怎么改、怎么验证。三个 TileLang/NPU 案例 + 一个 online LSE 模式。
>
> **注意**：本章把"算法收益"和"实现收益"分开写。有实测的给实测，
> 没有 dense baseline 的只给算法削减因子和实测吞吐，不编造加速比。

## 0. 算法侧到底在省什么

| 类型 | 改什么 | 本章案例 | 收益形式 |
|---|---|---|---|
| **访存复杂度** | 不物化 N×N 中间矩阵 | FlashAttention / online softmax | HBM 从 O(N²) 降到 O(N) |
| **稀疏/数据相关** | 只算 top-k | FlashMLA / sparse MLA | KV 读和 QK/PV 少 topk/SKV |
| **代数结构** | 用变换代替稠密矩阵乘 | Fast Walsh-Hadamard | O(D²) → O(D log D) |
| **数值/迭代** | 两遍归约 → 一遍 online | cross-entropy online LSE | logits 少读一遍 |

判断顺序：

1. **先算理论**：FLOPs、GM 字节数、片上内存、并行度；
2. **再看 roofline**：改完是 compute-bound 还是 memory-bound？
3. **最后看正确性**：数值稳定、数据相关成本（top-k 选择、索引生成）、边界。

---

## 1. 案例 A：FlashAttention 的 online softmax

### 1.1 朴素 attention 的问题

标准 attention：

```text
S = Q K^T            # [N, N]
P = softmax(S)       # [N, N]
O = P V              # [N, D]
```

朴素实现会把 `S` 和 `P` 写回 GM，再读回来做 softmax / PV。对 N=4096、
bf16、每个 head：

```text
S/P 各 4096² × 2 B = 32 MiB
S 写 + S 读 + P 写 + P 读 ≈ 128 MiB / head 的额外 HBM 流量
```

序列越长，这部分越占主导；而且片上放不下 N×N 矩阵。

### 1.2 online softmax 的原理

按 KV tile 遍历，维护两个 running 标量：

```text
m_new = max(m_old, rowmax(S_tile))
alpha = exp(m_old - m_new)
P_tile = exp(S_tile - m_new)
l = l * alpha + rowsum(P_tile)
O = O * alpha + P_tile @ V_tile
```

最后 `O = O / l`，LSE = `log(l) + m`。

关键点：

- **FLOPs 没有减少**，attention 仍然是 O(N²D)；
- 省的是 **HBM 流量和片上内存**：S/P 不再物化到 GM，Q/K/V/O 只读一遍；
- 这就是"IO-aware algorithm"：利用片上 SRAM 做 tile，改变的是访存复杂度。

### 1.3 TileLang 代码

`tilelang/examples/ascend/flash_attention/core.py`（Ascend 950 / BF16）：

主循环（`core.py:397`）：

```python
for kv in T.Pipelined(
    NUM_KV_BLOCKS,
    num_stages=PIPELINE_STAGES,
    annotations={"enable_offset": True},
):
    kv_step(...)   # QK GEMM -> softmax -> PV GEMM -> accumulate
```

online softmax 的更新（`core.py:178`）：

```python
alpha_reg = S.vexpdif(
    S.vld(old_m_ub[0], "NORM"),
    S.vld(m_ub[0], "NORM"),
    softmax_full,
)                                             # alpha = exp(m_old - m_new)
l_scaled = S.vmul(S.vld(l_ub[0], "NORM"), alpha_reg, softmax_full)
l_updated = S.vadd(l_scaled, S.vld(row_sum_ub[0], "NORM"), softmax_full)
S.vsts(l_ub[0], l_updated, softmax_full, "NORM_B32")
```

输出累加（`core.py:197`）：

```python
prev = S.vld(O_ub[i, c], "NORM")
cur = S.vld(O_tmp_ub[i, c], "NORM")
updated = S.vadd(S.vmul(alpha, prev, rescale_mask), cur, rescale_mask)
S.vsts(O_ub[i, c], updated, rescale_mask, "NORM_B32")
```

`vexpdif(a, b) = exp(a - b)`，把减法和指数合成一条 SIMD 指令；这是
online softmax 在 950 上的关键指令。

### 1.4 实测（Ascend 950，BF16）

`examples/ascend/flash_attention/README.md`：

| Kernel | Shape | TileLang | Torch SDPA | 对比 |
|---|---|---|---|---|
| MHA | `SEQ_LEN=4096, D=128` | **26.8 us · 320.1 TFLOPS** | 28.94 us · 296.8 TFLOPS | TileLang 快 **1.08×** |
| GQA | `S1=8192, G=32, S2=8192, D=128` | 3030 us · 362.8 TFLOPS | **2864 us · 383.9 TFLOPS** | Torch 快 1.06× |
| GQA backward（T.Stage fused） | 同上 | **6.418 ms · 428.3 TFLOPS** | — | 见下 |

**怎么读这张表**：

- Torch SDPA 本身也是 FlashAttention 类算法，所以这不是"FlashAttention vs
  朴素 attention"的对比，而是**同一算法下两个实现的对比**；1.08× 说明
  TileLang 在 NPU 上把算法实现到位了。
- 真正的算法收益是 HBM 流量从 O(N²) 降到 O(N)/head，长序列时差距会放大；
  这里没有朴素 attention 的实测基线，不能声称"算法带来 1.08×"。
- backward 的 6.418 ms 相对基线 6.834 ms（−6.09% 时延、+6.49% 吞吐）来自
  UnitFlag/FixPipe/buffer 版本等**实现优化**，不是算法变化，讲课时要分开。

### 1.5 边界

- 这个 Ascend 实现固定 `head_dim=128`、`block_kv=128`、BF16 输入；
  没有 causal mask / dropout / varlen；
- 适合长序列、memory-bound 的 prefill；decode 的瓶颈可能在 KV gather，
  更接近下一个稀疏案例；
- 如果序列很短、S/P 本来就放得下，online softmax 的额外 rescale 可能不划算。

---

## 2. 案例 B：FlashMLA 的稀疏 top-k（DeepSeek）

### 2.1 原理

Dense MLA 对每个 query 读全部 SKV 个 KV：

```text
S = QK^T        # 读 SKV 行 KV
O = softmax(S) V
FLOPs ∝ SKV
```

Sparse MLA 先由 indexer 选出 top-k 个 KV 位置，只对它们做 attention：

```text
S = QK[Indices]^T      # 只读 topk 行 KV
O = softmax(S) V[Indices]
FLOPs ∝ topk
```

算法削减因子 ≈ `SKV / topk`。以 FlashMLA prefill 的实测配置为例：
`KV=4096, topk=640`，**KV 读和 QK/PV 计算都少约 6.4×**。
decode 的 topk 由主 cache 128 + extra cache 512 组成，具体削减因子取决于
cache 大小。

因为 top-k 仍然要 online softmax，所以它同时继承了案例 A 的"不物化 N×N"
和本案例的"只读 top-k"两个收益。

### 2.2 TileLang 代码

`tilelang/examples/ascend/flashmla/kernel.py`（Ascend 950）：

```python
# kernel.py:455 主循环（结构节选）
for step in T.Pipelined(...):
    load_metadata(...)   # 只加载 top-k indices
    gather_kv(...)       # 只搬 indices 选中的 KV 行
    # S = Q @ K_gathered
    softmax_vf(...)      # online softmax
    pv_gemm(...)         # O += P @ V
```

关键片段：

- `load_metadata`（`kernel.py:192`）：把 top-k indices 读进 UB，生成
  `smaller/larger` 成对地址，供 gather 使用；
- `gather_kv`（`kernel.py:231`）：按 pair 做 `T.copy`，只搬选中的 KV 页；
  支持 0/2 burst、无效 index、FP8/FP4 双 cache；
- `softmax_vf`（`kernel.py:78`）：online softmax，`vexpdif` 做
  `exp(x*scale - max)`，`scaling_max`/`factors` 做跨 tile rescale；
- `pv_gemm`（`kernel.py:62`）：`O += P @ V`，按 d 维分块。

### 2.3 实测（Ascend 950DT，CANN 9.3.0）

`examples/ascend/flashmla/README.md`：

| 场景 | 配置 | 实测 |
|---|---|---|
| BF16 prefill | 4096 Q，4096 KV，topk=640 | **约 405 TFLOPS** |
| FP8/FP4 decode | batch=512，4 q，topk=128（FP8 主 cache）+ 512（FP4 extra） | **约 362 TFLOPS** |

这是 kernel-only 计时、每次 launch 前 flush L2，只计 QK/PV 矩阵乘。

另一个 NPU 数据点：`ops-tilelang` 的 `sparse_mla_fwd`
（`docs/sparse_mla_fwd/README.md`）在 Ascend950DT 上：

| Shape | 时延 | 有效带宽 |
|---|---:|---:|
| `b=1,s=128,skv=256,h=16,hkv=1,topk=64` | 121.2 us | 39.6 GB/s |
| `b=1,s=64,skv=128,h=64,hkv=1,topk=64` | 98.2 us | 92.6 GB/s |
| `b=1,s=64,skv=128,h=64,hkv=4,topk=64` | 129.6 us | 73.9 GB/s |

msprof：MTE2 占比约 98%、MAC 约 6%、Cube 利用率约 73%——典型
**访存受限**，瓶颈在稀疏 KV gather 的搬入带宽。

**口径说明**：

- 仓内没有 dense MLA 的对照数据，所以不能声称"稀疏带来 6.4× 端到端加速"；
  6.4× 是算法上少读/少算的 KV 比例。
- 405/362 TFLOPS 是实测吞吐，说明稀疏算法在 950 上实现了高效率；
  它的价值在长上下文/大 cache 下会放大。

### 2.4 边界

- top-k index 的质量决定精度；index 生成本身有成本（另一颗 kernel 或
  indexer）；
- gather 是随机行读，带宽/延迟取决于索引分布和 page 布局；
- topk 必须对齐（如 64 的倍数），无效 index/padding 要正确处理；
- 负载均衡：不同 query 的有效长度不同，需要 `Lengths`/mask。

---

## 3. 案例 C：Fast Walsh-Hadamard Transform

### 3.1 原理

Hadamard 变换 `y = scale · H_D x`，其中 `H_D[k,j] = (-1)^popcount(k & j)`。
直接做稠密矩阵乘：

```text
D=128：每行 128×128 = 16,384 次 MAC = 32,768 FLOPs
还要存 H_D（128×128 = 16,384 个元素）
```

Sylvester 结构允许原地蝶形（butterfly）：

```text
for stage in range(log2 D):
    for each pair (i, i+2^stage):
        a, b = x[i], x[i+2^stage]
        x[i]         = a + b
        x[i+2^stage] = a - b
```

D=128 时：

```text
7 stages × 64 butterflies = 448 个蝶形 = 896 次 add/sub = 896 FLOPs
32,768 / 896 ≈ 36.6× 更少的 FLOPs
且不需要 H_D 矩阵
```

这就是"代数结构"类算法优化：不是少读一点，而是把 O(D²) 变成 O(D log D)。

### 3.2 TileLang 代码

`ops-tilelang/src/cann_ops_tilelang/tensor/hadamard_transform_kernel.py:44`：

```python
packed = S.vld(x_ub[first_row + member, 0])
even = S.vcvt(packed, T.float32, part=0)
odd = S.vcvt(packed, T.float32, part=1)
values[2 * member] = S.vadd(even, odd)       # 第 1 级蝶形
values[2 * member + 1] = S.vsub(even, odd)
for _ in T.unroll(6, explicit=True):          # 后 6 级
    lo, hi = S.vdintlv(values[2 * member], values[2 * member + 1])
    values[2 * member] = S.vadd(lo, hi)
    values[2 * member + 1] = S.vsub(lo, hi)
# 最后乘 scale，vcvt 回 bf16，PK_B32 打包写回
```

- `vdintlv` 把偶数/奇数 lane 拆开，正好对应蝶形的配对；
- D=128 共 7 级：1 次 even/odd 拆分 + 6 次 `vdintlv`；
- 另一个 `_shuffle_row_macro` 用 lane xor 做蝶形，适合不同布局。

### 3.3 实测（Ascend 950，BF16，D=128，scale=1/√128）

`ops-tilelang/docs/hadamard_transform/README.md`：

| 输入形状 | 设备耗时 | 有效带宽 | 带宽利用率 |
|---|---:|---:|---:|
| `4×4096×16×128` | 53.07 us | 2528.88 GB/s | **83.09%** |
| `3×4096×16×128` | 40.61 us | 2478.99 GB/s | 81.45% |
| `2×4096×16×128` | 28.08 us | 2389.87 GB/s | 78.52% |

同卡饱和带宽 3043.69 GB/s。

**怎么读**：

- 83% 的带宽利用率说明：改完算法后，这个 op 已经是**访存受限**，
  不再是 O(D²) 计算受限；
- 仓内没有 dense H_D matmul 的对照数据，36.6× 是**FLOPs 的理论削减**，
  不是实测加速比；
- 在 D=128 这个 shape 上，dense 版本也可能被内存带宽盖住，所以
  "算法省了 36× FLOPs"不一定等于"端到端快 36×"；D 更大或 compute-bound
  时，算法收益才会直接体现。讲课时要把这个区别讲清楚。

### 3.4 边界

- D 必须是 2 的幂；不是 2 的幂要补零或换算法；
- scale 不自动归一化，调用方传 `D ** -0.5`；
- FP16 有 65520 溢出边界，kernel 内有精确判定；BF16/FP32 用 FP32 累加；
- 输入/输出布局和打包方式（NZ/ND）会影响带宽。

---

## 4. Bonus：cross-entropy 的 online LSE

同一个 online softmax 模式，也可以用在词表归约上。

两遍做法：

```text
pass 1: m = max(x)          # 读一遍 logits
pass 2: s = sum(exp(x - m)) # 再读一遍 logits
loss = log(s) + m - x[target]
```

一遍 online 做法：

```text
for each vocab chunk:
    m_new = max(m_old, rowmax(chunk))
    s = s * exp(m_old - m_new) + sum(exp(chunk - m_new))
    m = m_new
loss = log(s) + m - x[target]
```

`ops-tilelang/src/cann_ops_tilelang/loss/impl/cross_entropy_counted.py:19`：

```python
m = T.simd.vmax(block_max, run_max, full)
block_sum = block_exponential_sum(x_ub, valid, m, full, neg)
s = T.simd.vadd(
    T.simd.vmul(run_sum, T.simd.vexpdif(run_max, m, full), full),
    block_sum,
    full,
)
```

收益：V=129280 时，两遍要读 2V 个 logits，一遍只读 V 个——
**理论上少读一半 logits**。仓内没有两遍/一遍的对照表；benchmark 入口在
`tests/loss/test_cross_entropy.py:62`，可自己扫。

---

## 5. 算法侧优化的检查清单

1. 这个 op 的理论复杂度是多少？改算法后 FLOPs / 字节数 / 片上内存各降多少？
2. 改完是 compute-bound 还是 memory-bound？用同 shape 的屋顶校准。
3. 你的 baseline 是什么？是"朴素算法"还是"另一个优化实现"？
   不要把实现差异算成算法收益。
4. 数据相关成本算进去了吗？（top-k 选择、索引生成、gather 随机性）
5. 数值稳定性：online softmax 的 max/sum 更新、溢出、NaN、-inf 是否正确？
6. 形状/对齐/尾部：topk 是否 64 对齐？D 是否 2 的幂？mask 是否正确？
7. 有没有实测数据？没有 baseline 就只报算法削减因子 + 实测吞吐，不要编加速比。

---

## 6. 数据来源与口径

| 案例 | 代码 | 性能数据 | 平台 | 口径 |
|---|---|---|---|---|
| FlashAttention | `tilelang/examples/ascend/flash_attention/core.py` | `examples/ascend/flash_attention/README.md` | Ascend 950/950DT，BF16 | vs Torch SDPA；同一算法，不是朴素基线 |
| FlashMLA | `tilelang/examples/ascend/flashmla/kernel.py` | `examples/ascend/flashmla/README.md` | Ascend 950DT，CANN 9.3.0 | 绝对 TFLOPS；无 dense baseline |
| Sparse MLA | `ops-tilelang/src/cann_ops_tilelang/attention/sparse_mla_fwd_kernel.py` | `docs/sparse_mla_fwd/README.md` | Ascend950DT，msprof | 时延/带宽；MTE2-bound |
| FWHT | `ops-tilelang/src/cann_ops_tilelang/tensor/hadamard_transform_kernel.py` | `docs/hadamard_transform/README.md` | Ascend 950，BF16 | 带宽/屋顶；无 dense baseline |
| online LSE | `ops-tilelang/src/cann_ops_tilelang/loss/impl/cross_entropy_counted.py` | `tests/loss/test_cross_entropy.py` | NPU | 只有代码/原理，无对照表 |

> 本章的原则：**有 baseline 才谈加速比，没有 baseline 就谈复杂度削减和实测吞吐。**
> 培训时把这句话先讲出来，后面的数字才不会被误读。
