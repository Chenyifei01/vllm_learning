# Qwen4 稀疏注意力（QSA）简述及算子分析

> 从第 2052 个 token 开始，追踪一次选组、查页与注意力计算
>
> 算法与源码分析 · 2026-12-18 修订 · [可运行的 NumPy 示例](qsa_demo.py)

---

> **摘要**
>
> Qwen4-35B-A3B 的 40 个主干解码层中，30 层用 Gated DeltaNet 更新递推状态，另 10 层用 Qwen Sparse Attention（QSA）直接访问历史位置。QSA 为索引器单独学习一套查询和键，每 4 个位置压成一个索引键，每行最多选 512 个完整组，再补上当前未满组的尾部。主注意力回到这些位置，使用逐 token 的 K、V 计算输出。
>
> 本文从一个容易算错的边界出发，推导候选集合与开销，沿 vLLM 源码追踪组号到物理页的转换，再讨论昇腾上如何合并相邻查询的读取、切分长归约和验证结果。单行主注意力最多访问 2051 个位置，索引器扫描的历史仍随上下文增长。两部分要分别计量。

**关键词**　Qwen4、QSA、稀疏注意力、Top-K、Paged KV Cache、Online Softmax、vLLM、昇腾

> **阅读说明**
>
> 以 [Qwen4-35B-A3B 模型卡][card] 和 [`c93e56b8` 的 `text_config`][cfg] 为准。假定单条无填充文本、因果推理、无推测索引复用，位置从 0 开始。形状默认给出张量并行切分前的逻辑值。第三、四节按 Transformers 参考实现推导，第五、六节读指定提交，第七节是理论计数，第八节给出昇腾设计示例。第 5.5 节引用公开的 AMD 实测。本文自测仅使用 CPU 合成输入，未测 NPU 性能。

## 一、引子　2048 个位置的预算，为什么能看见 2051 个？

设模型正在处理一段长文。当前查询前面已有 2050 个 token，加上自己，因果注意力可以看到 2051 个位置。打开模型配置，能读到两个数字。

```json
{
  "indexer_budget": 2048,
  "indexer_compress_ratio": 4
}
```

如果按单个 token 排名，应该有 3 个位置被舍弃。QSA 的结果却是全部可见。它先把前 2048 个位置分成 512 个完整组，恰好全部入选。末尾 3 个位置还凑不成一组，直接加入主注意力。

再输入 1 个 token，原先的尾部凑成了第 513 个完整组（组号 512）。此时要从 513 组里选 512 组，第一次有一整组退出当前行的注意力。**刚刚补齐的那一组也参加竞争。** 如果新组分数严格低于其余 512 组，当前行连自己的位置都不会选中。若最低分并列，还要看 Top-K 怎样打破平局。

![图 1　四层一组的解码器和 QSA 的两条数据路径](assets/fig1_architecture.png)

*图 1　依据 [Qwen4 架构说明][blog]、[配置][cfg]和[注意力实现][hf]绘制。只画注意力与 MoE 的排列，省略第二层特有的 n-gram 嵌入等模块。上路压缩索引 K，下路保留逐位置的主 K、V。可对照 Qwen 团队在前代 Qwen3.8-Next 报告中的[架构原图（图 1）][paperfig1]和[选组原图（图 3）][paperfig3]。*

这个例子引出两个工程问题。既然前 2051 行全选，能否省去打分和 Top-K？到了长序列，虽然入选数量几乎固定，为什么注意力仍会越来越慢？先看 QSA 在整个模型中承担的工作。

## 二、从稠密 GQA 到混合注意力

### 2.1 三层更新状态，一层回看历史

在普通因果注意力中，位置 `t` 的查询可以看到从位置 0 到位置 `t` 的所有键。每个查询头都要计算 `t + 1` 个点积分数。分组查询注意力（Grouped Query Attention，GQA）让多个查询头共用 K、V，减少了 KV 头数。每个查询头仍然要处理整个可见前缀。

Qwen4-35B-A3B 对序列维又做了两层处理。

| 模块 | 如何保留历史 | 当前 token 如何使用历史 |
| --- | --- | --- |
| Gated DeltaNet（GDN） | 用门控和增量更新维护递推状态，另有短卷积状态 | 解码时读取、更新固定形状的状态 |
| QSA 的索引器 | 每 4 个位置生成一个压缩索引键，另保留凑组所需的原始索引信息 | 按当前查询对可见整组打分，决定读哪些位置 |
| QSA 的主路 GQA | 保存逐位置的主 K、V | 对入选位置重新打分并求加权和 |

每 4 层的排列为 3 个 GDN 层加 1 个 QSA 层，各层还有 MoE 前馈子层。按从 1 开始的层号，QSA 位于第 4、8、…、40 层。以单步解码为例，GDN 的历史可以通过状态递推，QSA 则允许当前查询直接回看很远处的一段原文。两类层对缓存的需求不同，计算整模显存时应分开统计。

[Qwen3.8-Next 技术报告第 2.1.2 节][paper] 给出了这种索引器的设计背景。本文采用 Qwen4-35B-A3B 自己的头数、预算和层数，前代报告里的性能数字不用于估计本模型的收益。

### 2.2 把两套 Q、K 分清楚

记一次调度中待计算的查询行数为 `T`，注意力子层的输入 `X` 形状为 `[T, 2048]`。[`Qwen4MoeTextGatedResidual`][hf] 把 4 条各 2048 维的残差分支逐元素加权混合为这份输入。这里的混合门和主注意力输出上的 sigmoid 门各有一套参数。下表省略 batch 维，头数和维度取自[模型配置][cfg]，按[模型源码][hf]拆分投影结果。

| 路径 | 张量 | 逻辑形状 | 去向 |
| --- | --- | --- | --- |
| 索引 | `Q_idx` | `[T, 4, 128]` | 每行 4 个索引查询头 |
| 索引 | `K_raw` | `[T, 1, 128]` | 4 个位置池化成 1 个共享索引键 |
| 主路 | `Q`、门值 `G` | 各 `[T, 16, 256]` | Q 参与打分，G 在归一化输出上做门控 |
| 主路 | `K`、`V` | 各 `[T, 2, 256]` | 每个 KV 头供 8 个查询头复用 |
| 主路 | `O` | `[T, 16, 256]` | 拼成 4096 维，门控后投影回 2048 维 |

索引投影一共输出 `4 × 128 + 128 = 640` 维。主路的 `q_proj` 输出 `16 × 512 = 8192` 维，参考实现先恢复头维，再把**每个头**的 512 维拆成 256 维查询和 256 维门值。若把整行的前 4096 维当成 Q，后 4096 维当成门值，形状检查完全能通过，头与门值的对应关系却错了。

两条路都要用位置信息。该配置的主路头维是 256，旋转比例为 0.25，得到 64 个旋转维度。索引路共用这份旋转信息，128 维中同样旋转前 64 维。把 0.25 再乘一次 128 就会误算成 32 维。

## 三、索引器怎样选出一行的位置

### 3.1 压缩键先求均值，再做归一化和旋转

记 `X[t]` 为位置 `t` 的输入，`R(p, v)` 表示用位置 `p` 的相位对向量 `v` 做部分旋转。`N_q` 和 `N_k` 分别表示查询和键的 RMSNorm。索引路有 4 个查询头和 1 个共享键头。用 `a` 表示查询头号，`b` 表示组号，`j` 表示键的位置。

```text
q = W_Q_idx[a] × X[t]
Q_idx[t, a] = R(t, N_q(q))
K_raw[j] = W_K_idx × X[j]
```

```text
j = 4 × b
k_mean = mean(K_raw[j : j+4])
K_idx[b] = R(j, N_k(k_mean))
```

这里的 `j : j+4` 包含从 `j` 到 `j+3` 的四行，沿位置维求均值。[`Qwen4MoeTextQSAIndexer.forward`][hf] 先用 FP32 算组均值，转回键的类型，再归一化，最后取**组首位置**的 cos、sin 旋转。四个原始键各自旋转后再平均，会混入四个位置的相位。先对每个键做 RMSNorm 也会改变它们在均值中的相对权重。

移植时还要核对归一化的权重约定。`Qwen4MoeTextRMSNorm` 先在 FP32 中计算 `x / sqrt(mean(x²) + 1e-6)`，再逐元素乘以 `1 + w`，最后转回输入类型。直接读取原始权重时要加 1。若加载器已将偏移折入权重，就不要在内核中重复加。

分块 prefill 时，这一步需要跨调用保存信息。例如第一块结束于位置 9，已有两个完整组和位置 8、9 两个尾部键。下一块处理位置 10、11 时，要找回 8、9 的原始索引键，四个一起求均值，用位置 8 的相位旋转。若从新块开头重新按 4 分组，后面的缓存槽位也会跟着错位。

### 3.2 每个头先做 ReLU，再把四个分数相加

当前行的可见长度为 `L = t + 1`。将 `L` 除以 4，整数商 `B = L // 4` 是可见完整组数，余数 `r = L % 4` 是尾部长度。对于每个可见完整组（`0 ≤ b < B`），[Transformers 参考实现][hf] 将查询和压缩键转为 FP32，按下式打分。

```text
q = Q_idx[t, a]
d[a] = dot(q, K_idx[b])
sum_pos = sum(ReLU(d))
s[t, b] = sum_pos / sqrt(128)
```

这里的 `d` 收集 4 个查询头的点积，`ReLU` 逐元素计算，`sum` 沿头维求和。假设四个点积是 `[3, -4, 2, -1]`，逐头 ReLU 再求和得到 5，先求和再 ReLU 得到 0。将这两步融合进一个内核时也要保留运算次序。[论文式 (15)][paper] 与 [vLLM 的两种分页打分内核][vselect] 都省略了 `1 / sqrt(128)`。公共正因子在实数下不改变排名，直接比较分数时要先统一尺度。

只有满足 `4b + 3 ≤ t` 的组能进排名。整段 prefill 即使已经算出了后面各组的压缩键，也必须按**每一行**的可见组数限制 Top-K，否则早期查询就能从组均值中读到未来信息。

### 3.3 从组号还原位置

[论文式 (16) 和式 (19)][paper] 分别给出整组预算和补尾规则。论文允许先向上取整再截断，[`Qwen4MoeTextConfig.validate_architecture`][hfcfg] 则要求预算能整除压缩比。本模型用 `2048 / 4 = 512`，两种写法一致。

用 `groups[t]` 表示按分数选出的 `min(B, 512)` 个组号组成的集合。将整组展开后，再补上末尾不足 4 个的位置，就得到主路实际可见的位置集合 `S[t]`。

```text
full = {4b + u | b ∈ groups[t],
                 u ∈ {0,1,2,3}}
tail = {j | 4B ≤ j < L}
S[t] = full ∪ tail
```

入选的完整组互不重叠，尾部也落在整组之外。每行有效位置数等于入选组数乘以 4 再加上尾部长度。

```text
B = L // 4
r = L % 4
M(L) = 4 × min(B, 512) + r
```

![图 2　可见长度从 2051 到 2052 时的整组与尾部](assets/fig2_boundary.png)

*图 2　按 [`select_compression_indices`][hf] 的规则绘制。[示例脚本](qsa_demo.py#L82-L124) 令组 512 得分为 0，其余完整组得分均为正。无论哪一组落选，长度 2052 时这一行都恰好使用 2048 个位置。*

四个点积均非正的组，经过 ReLU 后都得 0。`select_topk_indices` 默认调用 [`torch.topk`][topk]，同分时不保证优先保留较小的组号。脚本为了便于复算，特意采用稳定排序。

下表中，`L` 是可见长度，`B` 是可见完整组数，入选列按组计，`r` 是尾部长度，`M(L)` 是主路实际访问的位置数。最后一行的 1M 个位置（1,048,576）恰好组成 256K 个完整组（262,144）。

| L | B | 入选 | r | M(L) |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0 | 0 | 3 | 3 |
| 4 | 1 | 1 | 0 | 4 |
| 2048 | 512 | 512 | 0 | 2048 |
| 2051 | 512 | 512 | 3 | 2051 |
| 2052 | 513 | 512 | 0 | 2048 |
| 2055 | 513 | 512 | 3 | 2051 |
| 8192 | 2048 | 512 | 0 | 2048 |
| 1M | 256K | 512 | 0 | 2048 |

模型的 `indexer_budget` 以 token 计，Top-K 的输入以组计，物理 KV Cache 又按页组织。后面遇到一个 `block`，先看它是 4 个位置的索引组、缓存页，还是内核一次处理的计算块。

## 四、主注意力怎样算出一个头的输出

### 4.1 选组只确定可见集合

16 个主查询头共用这一行的位置集合 `S[t]`。查询头 `h` 对应的 KV 头为 `g = h // 8`。主路对 Q、K 分别做 RMSNorm 和各自位置的部分 RoPE，V 保持投影结果。固定位置 `t` 和查询头 `h`，对集合中的每个位置 `j` 计算分数。下式中的 `Σ` 对 `S[t]` 中的位置求和。

```text
q = Q[t, h]
z[j] = dot(q, K[j, g]) / 16
w[j] = exp(z[j])
u = Σ (w[j] × V[j, g])
O[t, h] = u / Σ w[j]
```

头维为 256，因此点积的缩放因子为 `1 / sqrt(256) = 1/16`。选完组就可以丢弃索引分数 `s[t, b]`。一个组即使排名第一，其中某个位置在某个主查询头上的注意力权重仍可能接近零。头与头之间共享的是读取地址，每个头各算自己的权重。

将各头结果拼接，逐元素乘上对应的 sigmoid 门，再经过输出投影。下面的 `concat` 按头号顺序拼接一行中的 16 个头，`⊙` 表示逐元素乘法。

```text
heads = concat(O[t])
gate = sigmoid(concat(G[t]))
y[t] = W_O × (heads ⊙ gate)
```

[Transformers 的 eager 路径][hf] 用了两道掩码，各管不同的错误。

1. **选组前**，`select_compression_indices` 把不可见组的分数设为 `−∞`。无效选择记为 `-1`，整组展开区补到 2048 列，另接 3 个尾槽。再按累计有效位置数将下标映回 KV 列。可见位置很少时，张量也可以有 2051 列。
2. **主路打分后**，[`build_selection_mask` 和 `build_attention_mask_from_topk`][mask] 将无效下标送到额外一列再丢弃。选中列加 0，其余列加 `torch.finfo(dtype).min`。因果性已由选择结果决定，不能指望主路额外修正错误选入的未来位置。

接下来沿键维用 FP32 做 softmax，将概率转回查询类型后乘 V。这个写法便于核对语义。若仍计算了所有位置的点积，掩码再稀疏也省不掉这部分计算。

### 4.2 分块归一化与跨核合并

假设已经拿到选中的位置，每次只读 64 个。每个查询头维护三个量，分别是已处理的最大分数 `m`、相对这个最大值的指数和 `ℓ`，以及尚未除以分母的向量 `u`。初始时 `m = −∞`、`ℓ = 0`，`u` 为零向量。记当前块的有效位置集合为 `C`，块非空时按下式更新。`z[C]` 只包含有效分数，`Σ` 只对 `C` 中的位置 `j` 求和。

```text
m_new = max(m, max(z[C]))
α     = exp(m − m_new)
P[j]  = exp(z[j] − m_new)
ℓ_new = α × ℓ + Σ P[j]
pv    = Σ (P[j] × V[j, g])
u_new = α × u + pv
```

最后输出 `u / ℓ`。这里与[单独的 Online Softmax](../online_softmax/online_softmax.md) 有一个很实用的区别。单独的 softmax 最终要写出每个位置的概率，注意力只需要概率加权后的 256 维向量，因此每个块的指数值乘完 V 就可以释放。最大值发生变化时，旧分母和旧向量必须一起缩放。

如果几个核分别处理互不重叠的 KV 分片，第 `i` 片会给出一组 `(m[i], ℓ[i], u[i])`。合并时先把各片的指数换算到同一个最大值下。下面用 `I` 表示非空分片的编号集合，`Σ` 对这些分片求和。

```text
m_max = max(m[i] for i in I)
w[i]  = exp(m[i] − m_max)
num   = Σ (w[i] × u[i])
den   = Σ (w[i] × ℓ[i])
o     = num / den
```

也可以保存每片已归一化的输出 `o[i]` 和 `LSE[i] = m[i] + log(ℓ[i])`，用 LSE 的 softmax 作为合并权重。若两个分片分别含有 1 个和 3 个位置，且四个位置分数相同，权重应是 1/4 和 3/4。简单平均两个局部输出会让第一片的贡献翻倍。

空块直接跳过，空分片对合并贡献为零。若一开始就计算 `−∞ − (−∞)`，即便后面有有效数据，NaN 也可能已经写进累加器。有效文本行至少有一个位置，图捕获的填充行则要按后端约定单独处理。

## 五、沿 vLLM 源码追踪一次查询

本节固定 [vLLM `bbeefbde`][vroot]，选 NVIDIA 上普通分页 KV、BF16、Triton 主注意力这一条分支。源码还包含 FlashInfer、HiSparse 和量化路径。下面跟踪的是一条明确的调用链，便于和第六节昇腾实现对照。

### 5.1 配置里的 `full_attention` 到底走哪条路

[官方配置][cfg] 每四层出现一次 `full_attention`。读到这里，很容易把这十层都当成稠密注意力。沿下面三个入口继续看，就能找到 QSA。

1. [`transformers_utils/config.py`][vconfig] 对 `qwen4_moe` 做配置适配，交给 `Qwen4ExpConfig`。可以在 [Transformers v5.27.1 的 `Qwen4ExpTextConfig.__post_init__`][expconfig] 看到这套兼容配置如何将 `full_attention` 改写为 `indexed_attention`。前文使用的 [v5.27.1 原生 `Qwen4MoeTextConfig`][hfcfg] 也执行这一改写。两处代码分别用于解释 vLLM 的适配层与模型参考实现。
2. [模型注册表][vreg] 将 `Qwen4MoeForConditionalGeneration` 引向 `qwen4_exp` 实现。多模态入口把文本部分交给语言模型。
3. [`Qwen4ExpDecoderLayer`][vmodel] 遇到 `linear_attention` 构造 `QwenGatedDeltaNetAttention`。遇到 `indexed_attention` 时检查 `indexer_n_heads`，本模型取 4，构造 `Qwen4ExpQSAAttention`。

```text
Qwen4ExpQSAAttention.forward
├─ qkv_proj
├─ _run_qsa
│ ├─ QSAIndexer.forward
│ │ ├─ qsa_select_paged_decode
│ │ └─ qsa_select_paged_prefill
│ └─ Qwen4ExpQSAImpl.forward
│   └─ attend
└─ o_proj
```

*调用关系按 [nvidia/qsa.py][vq]、[nvidia/qsa_indexer.py][vi] 与 [nvidia/ops/qsa.py][vattn] 简化。`qkv_proj` 生成主路 Q、gate、K、V。索引器更新缓存后分别处理 decode 和 prefill 行，`o_proj` 负责输出投影。*

沿 `attend` 进入 [Triton 分片实现][vlaunch]，`qsa_sparse_paged_attention` 调用 `_qsa_sparse_paged_splitk`。后者先启动 `_qsa_sparse_paged_gqa_splitk_kernel` 计算各片，只在多分片时再启动 `_qsa_merge_splitk_kernel` 做合并。

普通分页 BF16 路径中，decode 段调用 `attend`。prefill 段仅在 `flashinfer_prefill is None` 时沿图中路径执行，否则调用 `qsa_sparse_paged_prefill`。满足条件时，`qkv_proj` 可一并计算索引 Q、K。后续的 `qsa_prepare` 则可融合归一化、旋转、门值整理和写缓存。两处融合分别由 `fuse_indexer_projection` 和 `use_fused_qsa_prepare` 控制。

### 5.2 三类缓存各自存什么

[索引器][vi] 分别用 `QSARawKeyCache` 和 `QSACompressedKeyCache` 保存原始索引键和压缩索引键。主注意力还维护一份逐位置的 KV 缓存。

| 缓存 | 写入内容 | 保留原因 |
| --- | --- | --- |
| 原始索引 | 近期的键及位置信息，环形存储 | 凑齐跨步、跨块的 4 个位置 |
| 压缩索引 | 已完成组的压缩键 | 未来查询仍要对这些组打分 |
| 主路 KV | 每个位置的主 K、V | 本次落选的组下次仍可能入选 |

[公共索引元数据][vmeta] 中的 `token_to_req` 回答“这行属于哪个请求”，`logical_positions` 回答“它在请求中排第几”，`visible_blocks` 限定可见完整组数。写缓存看对应缓存的 `slot_mapping`，读历史时查相应的 `block_table`。主路和压缩索引路的逻辑行单位不同，不能直接共用一个未经换算的下标。

[`QSAIndexer.forward`][vi] 先准备并更新缓存，再处理组选择。常规批次中，重排后的前段 decode 行按统一查询长度处理，后段 prefill 行可以来自不同长度的请求。打分和选组是两步。[`_topk`][vselect] 把 `visible_blocks` 传给选择后端。自动分派时，满足架构、组数、行宽和库版本条件的 SM100 设备可以选用 FlashInfer `gvr_2`，其余场景再按行数、步长和硬件能力选择 `cooperative_topk` 或 `persistent_topk`。主注意力使用 Triton，并不能确定 Top-K 使用哪个后端。

[`qsa_select_paged_prefill`][vselect] 把 `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` 换算成每批处理的行数。打分宽度按最长序列所需组数向上对齐到 64，受索引页表容量限制。FP32 工作区保证至少容纳一行页表满宽的分数，另有 1 MiB 的 Top-K 工作区，所以这个配置不能当成总显存上限。decode 则直接按压缩页表满宽分配分数矩阵。

以 1M 上下文末端为例，单行 262,144 个 FP32 组分数就占 1 MiB。若同时为 4096 行按最大宽度分配，需要 4 GiB 临时空间。这是分块前的估算。

### 5.3 从第 33 号组找到物理页

以第 33 号组为例，它展开到请求内位置 132、133、134、135。假设主路每页放 128 个位置，这四个位置在逻辑页 1，页内偏移为 4 到 7。假设该请求的页表开头为 `[7, 42, 3]`，就要读**物理页 42**。同一批次的另一个请求即使也选了组 33，物理页也可能完全不同。

下例中 `j` 是有效的请求内位置，`h` 是切分前的全局查询头号。真实内核还需校验请求、页号和填充标志。

```python
pages = block_table[request_id]
page, pos = divmod(j, page_size)
physical = pages[page]
g = h // 8
k = K_cache[physical, pos, g, :]
v = V_cache[physical, pos, g, :]
```

NVIDIA 这条路径的 `block_topk` 是 512。`QSAIndexer.forward` 写出每行 512 个 int32 组号，有效项靠前，空位用 `-1`。消费端的 [`qsa_selected_tokens`][vselect] 按列号展开整组，结合当前位置补尾。[分页注意力内核][vattn] 再查页表，直接载入所需的 K、V。用 `Gather → Attention` 描述算法很方便，实现时可以把 Gather 放进内核，省去整份中间 KV 的写出和重读。

[Triton 内核][vmath] 先把缩放系数乘上 `log₂(e)`，再用 `exp2` 算指数。BF16 路径保留 FP32 指数用于分母求和，送入 PV 的指数块先转成 V 的 BF16 类型。多分片时，局部归一化结果和以 2 为底的 LSE 都存为 FP32，合并时用 `exp2` 还原权重。单片归一化后或多片合并后，输出先舍入为 BF16，再转到 FP32 计算 sigmoid 门和乘法，最后写回 BF16。

### 5.4 从 2051 到 2052，哪些内核真的改变了行为

选定一个能顺着源码复算的例子。假设 SM90、TP=1、BF16、一个普通 decode 查询，Top-K 后端为 `auto`，打分矩阵行跨度是 4 的倍数。此时 [`qsa_select_paged_decode`][vselect] 先发起打分，再选择 [`cooperative_topk_body`][coop]。主路的 [`_qsa_sparse_paged_splitk`][vlaunch] 传入最大选择宽度 2051。此时 `base_programs` 等于 1 行乘 2 个 KV 头，[`_select_sm90_config`][vsm] 返回块宽 64、目标分片数 64。将 2051 除以 64 并向上取整，得到 33 个块。实际分片数为 `min(64, 33) = 33`。

| 长度 | 组数 | Top-K 内核 | 主路第 33 片 |
| --- | ---: | --- | --- |
| `L = 2051` | 512 | 直接写组号 0 至 511，无需排名 | 读 3 个尾部位置 |
| `L = 2052` | 513 | 进入直方图选择分支，从 513 组选出 512 组 | 仅有 2048 个有效位置，末片为空，写零向量和 `−∞` 的 LSE |

[内核循环][vmath] 用每行的 `valid_count` 限定实际处理的块数。第 33 片的编号是 32，当有效块数降到 32 时，它就不再进入循环。这个例子中，少做排名仍然要付打分和启动的成本。多输入一个 token，主路有效列数降了，按最大宽度启动的分片数却没变。上述结论来自固定版本的分派条件，其他硬件和批次需重新检查。

### 5.5 短 prefill 能否连打分也省掉

当一个普通 prefill 步骤中每行可见长度都不超过 2051，每一行都会保留自己的整个因果前缀。此时按因果掩码跑稠密 GQA 可以省掉打分、Top-K 和间接读取，仍需维护下一步可能使用的索引缓存。

判断依据是**包含缓存前缀的可见长度**。已经缓存 8192 个位置、本轮只送入 16 个 token 的请求，第一行也能看见 8193 个位置，不能套用这项优化。混合批次还要决定是否拆分请求，推测解码也可能依赖之前生成的索引。

[vLLM PR #74920 的原始测试记录][shortpr] 提供了一组可对照的实测。该 ROCm 提案在符合条件的短 prefill 中改用因果 `unified_attention`，仍然写缓存，MTP 层也保留了索引选择。测试使用两张 AMD R9700、TP=2、MTP=3、Qwen4-35B-A3B-FP8 权重、BF16 计算与 KV，`max_tokens=1`。

| 含聊天模板的输入长度 | 基线 TTFT，两组中位数 | PR TTFT，两组中位数 |
| ---: | ---: | ---: |
| 2020 | 267.0 / 264.7 ms | 193.6 / 193.2 ms |
| 2491 | 324.8 / 325.0 ms | 327.9 / 324.7 ms |

*数据直接取自 [PR 的 Result 和 Commands][shortpr]。作者按基线、候选、候选、基线的顺序启动独立进程，每次预热 2 轮、计时 10 轮。作者说明服务数据来自该 PR 较早的提交。*

这组数据只反映该 AMD 环境中的首 token 延迟，无法外推到上一节的 NVIDIA 实现或下文的昇腾实现。**2051 是可见集合相同的上界，实际提速还取决于设备和两条路径的开销。**

## 六、vLLM-Ascend 如何把选组结果交给稀疏注意力

本节固定 [vLLM-Ascend `3e8cd459`][aroot]，以普通单请求或混合请求、无上下文并行的路径为例。[Qwen4 适配指南][aguide] 将该模型列为实验性适配。上游和昇腾插件分别选取源码快照用于阅读，部署时还需按指南匹配版本。

### 6.1 同一行为什么会看到 512、515、2051 三种宽度

[`qsa_select_paged_tokens_lightning_v2`][ali] 根据缓存格式调 `lightning_indexer` 或 `quant_lightning_indexer`，传入可见长度和页表，取回组号。[`pack_qsa_group_indices_npu`][apack] 把整组与残余位置打包，交给主路。

| 宽度 | 单行各列的含义 | 如何得到尾部 |
| ---: | --- | --- |
| 512 | 上游 NVIDIA 普通路径的 512 个整组号 | 消费时按当前位置生成 |
| 515 | 昇腾紧凑格式的 512 个整组号和 3 个原始位置槽 | 尾槽记录未满组中的有效位置，无效填 `-1` |
| 2051 | 展开成 token 下标时的最大宽度 | 最多 2048 个整组位置加 3 个尾部位置 |

[`use_qsa_hotpath`][acap] 同时检查设备类型和三个优化模块是否可用。命中时直接分配 515 列。昇腾兼容分支可以分配 2051 列的缓冲区，却只用前 515 列传递紧凑数据。看见 `shape[-1] == 2051`，应继续看写入切片和消费者如何解释每一列。

假设 `L = 2051`，紧凑行最后三个数就是 `2048, 2049, 2050`，单位是 token。把它们当组号再乘以 4，就会读到请求之外。到了 `L = 2052`，这三个槽全部无效，组号 512 只有入选才会出现在前 512 个槽中。

### 6.2 Decode 按行读，prefill 可以在多行之间共享读取

[`build_qsa_request_plan`][adispatch] 用调度器给出的查询起止行和 `is_prefilling` 区分请求阶段。[`_dispatch_qsa`][aq] 再结合缓存格式和请求计划选择路径。

- **常规 decode** 走 [`qsa_gbsa_attention`][agbsa]。GBSA（Generic Block Sparse Attention）的块形状是 `[1, 4]`。[输入准备代码][aprep] 可以将有效组号按逻辑顺序排列，改善相邻读取的局部性。传给算子的计数只含完整组，`residual_block_mode=1` 让 GBSA 按可见长度补尾。逻辑顺序相邻的组跨页后未必物理相邻。
- **命中 Union 计划的 prefill** 按请求组织。单请求走 [`qsa_union_gbsa_attention`][aunion]，相邻的多个 prefill 请求合批时走同一文件里的 `qsa_union_gbsa_attention_batch`。`union_sparse_gen` 接收去掉末尾 3 个位置槽的整组索引，结合长度处理残组，按同一请求内最多 8 行构造并集。输出包括并集组号、有效数量和逐行掩码 `exact`。[UnionSparseGen][cannunion] 已在 `residual_block_mode=1` 下补过尾部。随后以 `[8, 4]` 的块形状调用 GBSA，传入 `attn_mask=exact` 和 `residual_block_mode=0`，避免重复补尾。
- **量化缓存** 还要看部署角色。[常规元数据路径][aq] 遇到 prefill 时，未量化主 KV 会建立 Union 计划。量化主 KV 还要求当前实例只生产 KV、不消费 KV（`is_kv_producer and not is_kv_consumer`）。命中时 `materialize_prepared_pages` 将需要的历史页与本步 K、V 组织为供当前步骤使用的 BF16 页。消费端可直接走带 scale 的量化 GBSA。权重量化格式、KV 存储格式和计算时的数据类型要分别核实。

早期 [`9649d5a7` 的分派代码][aold] 以 prefill 块开始时的已缓存前缀是否达到 24K 为条件，在 FIA 加掩码和 GBSA 之间选择。这个历史实现阈值与第三节的 2051 属于不同问题，不能挪到当前版本作为通用规则。

### 6.3 为什么合并读取后还要逐行做掩码

把预算临时缩到 2 个完整组，取同一请求中位置 12 和 13 的两个查询。第 12 行选组 0、2，加尾部位置 12。第 13 行选组 1、2，加尾部位置 12、13。

![图 3　两行候选集合、尾部与读取并集](assets/fig3_union.png)

*图 3　依据 [CANN UnionSparseGen 的 `exactMask` 定义][cannunion] 绘制。按组号升序排布，掩码值由 [`check_union`](qsa_demo.py#L126-L159) 复算。*

把这两行当作已有 12 个位置前缀、本步查询长度为 2 的请求。[`union_sparse_gen` 的调用参数][aunion] 取 `mask_type=1`，本地行号 `i` 从 0 开始，可见长度为 `14 − 2 + i + 1`，两行分别为 13 和 14。`exact` 对每个 KV 位置用一个 int32 存储可见关系。这里最低位给位置 12 的查询，次低位给位置 13 的查询。四个块的有效掩码前缀可直接算出。

| 组 | 位置 | `exact` | 可见范围 |
| ---: | --- | --- | --- |
| 0 | 0 至 3 | `[1,1,1,1]` | 仅第一行 |
| 1 | 4 至 7 | `[2,2,2,2]` | 仅第二行 |
| 2 | 8 至 11 | `[3,3,3,3]` | 两行都选 |
| 3 | 12 至 15 | `[3,2,0,0]` | 12 两行可见，13 仅第二行可见，14、15 无效 |

把所有主路分数设为 0，令标量 `V[j] = j`，softmax 加权求和就等于对允许位置取平均。位置 0 到 3 的值相加为 6，位置 8 到 11 的值相加为 38。由此可算出两种掩码的输出。

| 查询位置 | 使用本行选组和尾部 | 只在并集上做因果掩码 |
| ---: | --- | --- |
| 12 | `(6 + 38 + 12) / 9 = 56/9` | 0 到 12 的均值为 6 |
| 13 | 4 到 13 的均值为 8.5 | 0 到 13 的均值为 6.5 |

因果掩码能挡住未来位置，却挡不住同一前缀里由另一行选中的历史位置。**可以共用搬进来的 KV，每一行仍要按自己的选择集合计算最大值、分母和输出。**

按位置去重，最多省下 5 次重复引用。按 4 个位置一组搬运，4 个并集块则覆盖 16 个槽。只看两条有效查询，`2 × 16` 个格子中有 19 个有效。这个计数没有包含硬件对查询行数的补齐，不能直接折算为访存或计算收益。固定行数和各行的引用总数时，并集越大，可省的重复读取越少，矩阵中被掩掉的格子也越多。衡量合并效果时，可以同时统计各行引用的位置总数、并集去重后的位置数和内核实际执行的矩阵块数。

## 七、代价模型　主路有上限，索引仍要扫描历史

### 7.1 单个查询的 FLOPs

本节的头数、维度和预算取自 [Qwen4-35B-A3B 配置][cfg]。图表数值可用 [`check_costs`](qsa_demo.py#L161-L196) 复算。先只算一层、单条请求、一个查询。乘加计 2 FLOPs，忽略线性投影、旋转、归一化、ReLU、Top-K、门控和对齐补算。令 `B = L // 4`，`M = M(L)`。

| 部分 | 计算内容 | 运算量 |
| --- | --- | ---: |
| 稠密 GQA | 每个查询头对全部位置做 QK 和 PV | `4 × 16 × 256 × L` |
| QSA 索引 | 4 个索引头各扫描 `B` 个压缩键 | `2 × 4 × 128 × B` |
| QSA 主路 | 每个查询头对 `M` 个位置做 QK 和 PV | `4 × 16 × 256 × M` |

以 `L = 32768` 为例，索引路为 8,388,608 FLOPs，主路为 33,554,432 FLOPs，合计 41,943,040 FLOPs。稠密 GQA 为 536,870,912 FLOPs。只比较这几项，算术量之比是 12.8 倍。若仅用 `32768 / 2048 = 16` 来估计，就漏掉了索引打分。

### 7.2 KV 容量与单行读取量

继续假定索引键和主 KV 都为 BF16，不考虑张量并行复制、缓存命中和页内填充。主路每个位置含 2 个 KV 头，每个头有 256 个 K 元素和 256 个 V 元素，共 `2 × 2 × 256 × 2 = 2048` 字节。一个压缩索引键是 `128 × 2 = 256` 字节。

| 可见长度 | 主 KV 保留量 | 单行选中的主 KV | 单行扫描的索引键 |
| ---: | ---: | ---: | ---: |
| 8K | 16 MiB | 4 MiB | 0.5 MiB |
| 32K | 64 MiB | 4 MiB | 2 MiB |
| 64K | 128 MiB | 4 MiB | 4 MiB |
| 128K | 256 MiB | 4 MiB | 8 MiB |
| 1M | 2 GiB | 4 MiB | 64 MiB |

*表中 K 为 1024，M 为 `2²⁰`。按每个不同键值只读一次计，不含原始索引键、查询、写出、页表、分数工作区和量化参数。*

![图 4　单行 BF16 读取字节与点积计算量对照](assets/fig4_cost.png)

*图 4　根据[模型参数][cfg]和本节公式绘制的理论值。[脚本](qsa_demo.py#L161-L196) 输出全部 8 个采样点。左图为 BF16 有效载荷，右图为点积运算量，纵轴每单位为 `2²⁰` FLOPs。*

两条路的字节数在 64K 相等，点积运算量在 128K 相等。实际设备上，主 KV 是间接读取，索引键更容易顺序读取，缓存复用和数据格式也可能不同。两个交点适合用来挑选 profiling 形状，不能当作实测瓶颈切换点。

在 1M 上下文中，单行只选约 4 MiB 的主 KV，该层仍需为历史主 KV 保留约 2 GiB。若十层都以此格式完整驻留，仅这十层的主 KV 就约 20 GiB。历史组下次还可能入选，因此压缩每次读取的集合，与压低整个缓存的常驻容量，是两个要分别解决的问题。

### 7.3 整段 prefill 不能只看最后一行

从空前缀开始做长度为 `N` 的 prefill。按每个查询头统计，稠密因果注意力有 `N × (N + 1) / 2` 个有效位置对。QSA 主路则要把各行的有效位置数相加，即 `M(1) + M(2) + … + M(N)`。

| 提示长度 | 稠密位置对 | QSA 位置对（减少比例） |
| ---: | ---: | ---: |
| 2051 | 2,104,326 | 2,104,326（0%） |
| 2052 | 2,106,378 | 2,106,374（约 0.00019%） |
| 4096 | 8,390,656 | 6,295,552（约 24.97%） |
| 8192 | 33,558,528 | 14,690,304（约 56.22%） |

长度 4096 时，最后一行少算一半位置，整段主路只少约四分之一。长度 2052 时，整段每头只少 4 个位置对。若为了省这 4 对，整批改走另一套打分、Top-K、访存路径，首 token 延迟甚至可能上升。

预算饱和后，每 4 行的主路有效位置数依次为 2048、2049、2050、2051，合计 8198，平均每行 2049.5 个。主路有效位置对随 `N` 线性增长。索引路每行要扫描 `L // 4` 个完整组。把 `L` 从 1 到 `N` 的扫描次数加起来，查询与组的配对总数约为 `N² / 8`。每 4 个位置压成一个键降低了系数，完整索引扫描在 prefill 中仍是二次复杂度。若要进一步缩短长序列时间，应分别测量索引扫描、Top-K 和主注意力，而不能只优化主路的 softmax。

## 八、昇腾上的算子设计

下面以 Ascend 950DT、TP=1 为例，推导一个 BF16 主路实现。第六节给出了已有算子的调用方式。本节中的 tile、缓冲和分核数是为了说明如何估算资源而选的起点，实际 GBSA 内核的分块要以相应版本的实现或 profiling 为准。

### 8.1 先划清算子接口

先保留三个可单独对拍的步骤。这样即使最终做融合，也能分辨错误来自打分、索引换算还是归一化。

| 步骤 | 输入 | 输出 | 检查项 |
| --- | --- | --- | --- |
| 缓存准备 | 投影结果、位置、各路写入槽位、原始索引键 | 旋转后的 Q、门值、主 KV 和压缩索引缓存 | 跨块凑组、池化顺序、组首相位 |
| 索引选择 | `[T, 4, 128]` 的索引 Q、压缩键、可见组数、索引页表 | `int32[T, 512]` 组号，按接口补尾槽 | 无未来组、无重复、组号与位置单位 |
| 分页稀疏 GQA | 主 Q、主 KV 页、主页表、组号、行到请求映射、位置 | 门控前 `[T, 16, 256]` 或约定的门控后结果 | 头映射、逐行掩码、归约、舍入顺序 |

索引器扫描的 `B` 可以达到 262,144。一个查询的全部 FP32 组分数需要 1 MiB，不能直接驻留单个向量核的 UB。可以按组号区间分片，局部先选出至多 512 个候选，再对候选归并。若分数相同，局部和全局采用相同的次序规则。一个组在本片已有至少 512 个组排在它前面，就不可能进入全局前 512。

例如每片 4096 组，每行聚合后的 FP32 分数占 16 KiB。512 对 `(float32 score, int32 group_id)` 占 4 KiB。到 1M 时共有 64 片，若把所有候选都写回全局内存，每行还要写 256 KiB。此时可比较核内滚动归并与多核分层归并。前者节省中间写回，后者增加单行并行度。两者都要给原始打分块、排序临时区和尾片留出空间。

### 8.2 主路的数据流与分核

以一条 decode 查询、一个 KV 头为任务单位。这个 KV 头对应 8 个查询头。每次取 16 个完整组，共 64 个位置，按 `[8, 256] × [256, 64]` 得到分数，应用掩码和第四节的归一化更新，再按 `[8, 64] × [64, 256]` 累加输出。

![图 5　按 KV 头复用、分段归约的昇腾主路设计](assets/fig5_tile.png)

*图 5　本文的分工示例，箭头表示数据依赖。P 是相对更新后行最大值的指数块。可对照[《昇腾 950 NPU 架构白皮书》图 4-6 原图][hwmix]和 [CANNBot-DSL 的混合计算示意图][amix]查看核间数据通路。*

1. **按页取数。** 先排除无效组号，再查物理页和页内偏移。页长 128 且从逻辑位置 0 对齐时，同一完整组不会跨页。以[昇腾插件的两种页布局][alayout]为例，单看一份 BF16 的 K 或 V，每头每行是 512 字节。`PA_BNBD` 按 `[页,头,128,256]` 存储，同一头的 4 行连续，占 2 KiB。`PA_BBND` 按 `[页,128,头,256]` 存储，两个头交错，同一头相邻行起始地址相差 1024 字节。
2. **矩阵计算。** Cube 计算 `QKᵀ` 和 `PV`。一个 KV 头下的 8 个查询头共用这块 K、V。单行只有 8 个有效矩阵行，要考虑硬件补齐的代价。多查询合并时可以增加有效行数，同时会引入并集掩码。
3. **向量计算。** Vector 将 FP32 分数除以 16，先遮掉无效列，再求行最大值和指数。用 FP32 指数更新分母，另将指数块 P 转为 BF16 送回 Cube 做 PV。Vector 将旧输出按 `α` 重缩放，再加上 FP32 的 PV 部分和。K 用完时，V 还在等待 PV，两个缓冲区的复用时点不同。
4. **归约写回。** 每个有效位置恰好参与一次。最后一片可能只有 1 到 3 个尾部位置，填充列在求最大值前就要屏蔽。跨核切分时，合并所有局部状态后再做门控和写回。

具体到 [950 系列的 Mix 算子][amix]，一个 Block 内有 1 个矩阵核（AIC）和 2 个向量核（AIV）。AIC 通过 L0C 把 QK 和 PV 的结果分行送到两个 AIV 各自的 UB，AIV 通过 UB 将 P 送回 L1。若为 8 个头预留 16 行，可把头 0 至 3 放在行 0 至 3，头 4 至 7 放在行 8 至 11。两个 AIV 各处理半块、各有 4 个有效头。填充行跳过归约，写回时按原头号还原。跨 Block 的分片结果可写入 GM 工作区，显式同步后合并，或再启动一个归约内核。

TP=1 时，不切 KV 的单请求单步只有 2 个主路任务。[白皮书表 3-1][hwcores] 列出 950DT 的多种核数配置。假设本次能用 28 个 Cube 核，试取每个 KV 头切 8 片，就有 16 个任务。2048 个位置可均分为每片 256 个位置，即 4 个 64 列的计算块。额外尾部单独处理或并入最后一片。若按 8 个头各写一份 FP32 的 `(m, ℓ, u)`，每个任务的有效写出为 `8 × (2 + 256) × 4 = 8256` 字节，16 个任务合计 129 KiB，还要由合并阶段读回。

当 batch 达到 16 且各请求都在做单步 decode，未切分就有 32 个任务。此时优先试不切分，避免额外的工作区和归约启动。实际并行度还会受 TP、有效行数、不同请求的上下文长度和可用核数影响。

### 8.3 一块数据能否放进片上

[白皮书表 4-2][hwmem] 按 AI Core 列出 512 KiB UB，分属两个 AIV，各有 256 KiB 物理容量。[CANNBot-DSL 设备规格][hw] 给出 `get_mem_size("ub")` 返回 248 KiB，以下按这个可规划值核算单个 AIV，L1 按每个 AIC 512 KiB 核算。K、V 为 BF16，行状态为 FP32。表中保守地给单个 AIV 也按 16 行预留空间，实际按 8.2 节分行后，行相关缓冲可以缩小。

| 存储 | 数据 | 字节数计算 | 小计 |
| --- | --- | --- | ---: |
| L1 | Q，单份 | `16 × 256 × 2` | 8 KiB |
| L1 | K、V，各两槽 | `2 × 2 × 64 × 256 × 2` | 128 KiB |
| L1 | 指数块 P，两槽 | `2 × 16 × 64 × 2` | 4 KiB |
| UB | K、V 共用两个搬运槽，按次序送往 L1 | `2 × 64 × 256 × 2` | 64 KiB |
| UB | FP32 分数与 BF16 指数，各两槽 | `2 × 16 × 64 × (4 + 2)` | 12 KiB |
| UB | 一份输出累加器和两份 PV 部分和 | `3 × 16 × 256 × 4` | 48 KiB |
| UB | 行统计、组号及本块地址暂存 | 按 1 KiB 和 4 KiB 预留 | 5 KiB |

假设分数缓冲在求完行最大值后可以原地改存 FP32 指数。L1 小计 140 KiB，约占 27.3%。单个 UB 小计 129 KiB，约占可规划空间的 52.0%。矩阵单元还要另算 L0A、L0B、L0C。单份 BF16 的 `256 × 64` 键块占 32 KiB，单份 FP32 的 `16 × 256` 输出块占 16 KiB。实际落地还需核算布局转换、对齐、临时空间、并发槽位与编译器分配。

试着把 KV 列数从 64 翻到 128。键块增至 64 KiB，恰好占满一个 64 KiB 的 L0B。即使 L1 和 UB 都还放得下，也要考虑把搬入 L0 的块再切小，才能在这里保留双缓冲。这是仅用 UB 剩余容量选 tile 容易漏掉的限制。

### 8.4 张量并行和形状分档

在第五节的 [上游头切分逻辑][vq] 中，Q 头按 TP 均分，KV 头数少于 TP 时按约束复制。TP=2 时每个 rank 有 8 个查询头和 1 个 KV 头。TP=4 时每个 rank 有 4 个查询头和 1 个 KV 头，同一逻辑 KV 头会在两个 rank 上各存一份。此时每份 KV 在本 rank 上的复用从 8 个查询头降到 4 个。容量和算术强度估计都要用本地头数重算。

索引器的切分方式不同。[`QSAIndexer`][vi] 使用 `ReplicatedLinear`，每个 rank 都有完整的 4 个索引查询头与 1 个索引键头。[融合投影][vq] 也保留这部分完整输出。若另行设计按索引头切分的实现，应先对各头的 ReLU 结果求全局和，再决定 Top-K。分别求局部 Top-K 后只合并候选一般不等价。以两头各取 Top-1 为例。三个组在两头的得分向量分别是 `[9, 0]`、`[0, 9]` 和 `[8, 8]`。前两个组各赢一个头，合计 16 分的第三组却会在局部筛选时丢失。按**候选组**切分才满足 8.1 节局部归并的前提。

| 形状或场景 | 建议先比较的实现 | 重点观察 |
| --- | --- | --- |
| 普通短 prefill，所有行 `L ≤ 2051` | 维护索引缓存的稠密因果路径与完整 QSA | 省掉的选择开销能否覆盖额外分派 |
| 长 prefill | 逐行稀疏与多行 Union | 候选重叠、无效矩阵格、临时分数峰值 |
| 小 batch decode | KV 不切分与 2、4、8 片 | 任务数、尾片、局部结果写回和合并 |
| 大 batch decode | 按请求和 KV 头分核，比较是否重排组号 | 页表访问、不同请求的负载差异 |
| 量化缓存 | 保持相同量化配方，分别测恢复页与直接消费 | scale、反量化、恢复页空间与主路耗时 |

## 九、正确性、精度和性能验收

### 9.1 先固定索引，再检查主路

端到端输出出现偏差时，先保存参考实现选出的组号，强制两边消费同一份索引。此时若误差消失，应优先排查池化、可见长度、分数与排名边界。若误差仍在，再查页表、掩码和累加过程。

沿用 [vLLM 上游 QSA 测试][vtest] 时，要分清三个用例各自检查了什么。

1. **选组。** [decode 与 prefill 的选择测试][tsel] 调用 `_qsa_select_paged_reference`。它先用 `_qsa_mqa_paged_reference` 从页表取键，以 FP32 做点积、逐头 ReLU、求和与缩放，再按可见范围选组。BF16 路径对每行组号排序后做整数精确比较，包括 `-1` 槽。FP8 路径比较有效数量，以及双方所选组在参考分数上排序后的结果。SM90 上该分数比较使用 `rtol=atol=1e-3`。
2. **展开。** [`test_qsa_block_expansion_correctness`][texp] 用 `_expand_qsa_indices_reference` 检查 `qsa_hisparse.expand_qsa_block_indices` 展开的组内位置、尾部和无效槽。移植时可另加页序打乱、跨块凑组和请求隔离的检查。
3. **分页主路。** [`test_qsa_sparse_paged_attention_correctness`][tmain] 直接构造组号，通过上一步被测的展开函数生成逻辑位置，再用 `_qsa_sparse_paged_attention_reference` 做分页取数、头映射和 FP32 注意力，外层乘 sigmoid 门。该用例采用 `rtol=2e-2, atol=2e-2`。其中 BF16 的查询头与 KV 头组合为 `(24,2)`、`(12,1)` 和 `(6,1)`。核对本模型还要补 `(16,2)` 及相应 TP 分片。主路用例通过也不能证明从索引打分到选组的整条链路正确。

第三节的同分情况可以单独诊断。先检查高于截断分数的组是否都选中，以及低于截断分数的组是否都落选，再查边界同分组的取舍。诊断结果单独记录，保留上游 BF16 用例的原始比较要求。

同一条公式在三份代码中有不同的舍入时点。以 BF16 路径为例。

| 实现 | 舍入与门控 |
| --- | --- |
| [Transformers eager][hf] | 完整 softmax 后的概率转回 BF16 再做 PV，输出与 sigmoid 门逐元素相乘。 |
| [vLLM 分页参考测试][tmain] | 用 FP32 归一化概率做 PV，结果转 BF16，再乘 BF16 门张量的 sigmoid 值。 |
| [vLLM Triton 分片内核][vmath] | 未归一化的指数块转 BF16 做 PV，分母保留 FP32。归一化和合并后先舍入到 BF16，转 FP32 做 sigmoid 和乘法，再转回 BF16。 |

单测本仓库 [`online_softmax`](../online_softmax/online_softmax.md) 时，FP16、BF16、FP32 都以同设备同输入类型的 PyTorch softmax 为 Golden，使用 `rtol=8e-3, atol=1e-5`。该容差用于概率张量，分页注意力输出沿用相应用例的参考与容差。

### 9.2 测试矩阵

| 用例 | 关心的问题 |
| --- | --- |
| `L` 取 1、2、3、4、5 | 零个完整组也有尾部，第一次凑满后不重复追加 |
| `L` 取 2047、2048、2049、2051、2052、2055、2056 | 预算饱和前后，新完整组分别构造最高分、最低分、边界并列 |
| 前缀 10 加 2 个新位置 | 跨块找回位置 8、9 的索引键，确认组首相位 |
| 页长 128，位置 127、128、129，物理页乱序 | 跨页、页内偏移、请求隔离、负填充槽 |
| 两条不等长请求、同一逻辑组号、不同页表 | 批次重排后行号与请求号对应，Union 不能跨请求串读 |
| 1、2、4、8 个 KV 分片，某片为空 | 合并前后的分母、最大值、门控舍入与空片处理 |
| 不同查询行完全重合、部分重合、完全不重合 | 并集复用收益、逐行掩码和尾部可见性 |

### 9.3 在 CPU 上复算选组、掩码和开销

在本文目录下运行 [`qsa_demo.py`](qsa_demo.py)，只依赖 NumPy。

```bash
python3 qsa_demo.py
```

脚本直接构造打分前的 4 个 128 维索引查询、压缩键和单个 256 维主查询头。它将 4096 个主路位置打散到 32 个物理页，每页 128 个位置。用独立的优先级阈值构造稠密布尔掩码，再对比显式取出选中位置、按乱序页表每 64 个位置做一次 online 更新两条路径。

本次在 CPU 上用 Python 3.12.3、NumPy 1.26.4 和 FP64 运行。8 个长度的有效位置集合全部一致，两条路径相对稠密掩码的最大绝对误差为 `4.441e-16`。另用 [`check_split_merge`](qsa_demo.py#L58-L80) 复算第 5.4 节的 33 片合并。末片在长度 2051 时有 3 个位置，2052 时为空，两次合并结果都与稠密掩码相符。图 3 中的 16 个槽逐项通过掩码检查，逐行掩码输出为 `6.222222` 和 `8.500000`，只使用因果掩码则为 `6.000000` 和 `6.500000`。

`check_costs` 另用整数计数复算第七节的四组 prefill 数据和图 4 的八个长度，检查两路读量和点积运算量分别在 64K、128K 相等。脚本省略了模型权重、线性投影、归一化、RoPE、输出门和设备内核，FP64 自检阈值仅用于本例。

### 9.4 性能数据要怎样采

建议在同一设备、相同模型精度、相同调度参数下，分别跑短 prefill、长 prefill 和固定历史长度的单步 decode。先选 2051、2052 验证分派，再选 8K、32K、64K、128K 检查开销变化。控制输入和候选分布，充分预热后交替测量基线与候选，保留每轮结果和离散程度。

| 计时范围 | 建议记录 | 能回答的问题 |
| --- | --- | --- |
| 索引准备与打分 | 可见组数、实际扫描宽度、临时矩阵峰值 | 长序列时间是否主要花在扫描压缩键 |
| Top-K 与打包 | 选择时延、局部候选写回量、尾部处理 | 归并和格式转换占了多少时间 |
| 稀疏主路 | 并集大小、页数、矩阵块数、搬运与计算时间线 | 少读的数据是否足以抵消额外掩码和补算 |
| 一层 QSA | 从输入投影至输出投影，含量化、写缓存和合并 | 单个内核的收益是否被前后处理抵消 |
| 模型服务 | 首 token 延迟、每输出 token 时间、吞吐和峰值显存 | 同一负载下，用户等待时间或可服务并发是否改善 |

有并发的流水段不能把各内核时延直接相加。报告层级收益时，以同一请求依赖链的起止时间为准。做性能对照还要区分两个问题。验证短序列优化时可以直接对比等价的稠密因果注意力。验证长序列稀疏实现时应保持选组语义一致，若要与全量注意力比较，则应同时报告两者可见集合与模型质量的差异。

## 十、小结

从一个具体的组号回看 QSA，可以把整个过程拆成三件事。

- **模型决定看哪里。** 4 个位置共用一个索引键，最多选 512 个完整组。尾部单独保留，因此第 2052 个 token 才第一次需要舍弃一组。
- **框架决定怎样找到数据。** 组号对应请求内的逻辑位置，页表把位置映射到缓存。512、515、2051 可以描述同一个查询在不同阶段的表示。
- **算子决定怎样复用数据。** 同一 KV 头下的查询头可以共享读取，相邻查询也可以取候选并集。每一行的可见集合、归一化分母和累加状态始终独立。

如果接下来只做一个性能实验，可以固定模型、batch 和缓存格式，把上下文从 8K 加到 128K，在同一张图上画出索引打分、Top-K、稀疏主路三段时延。主路选中的位置几乎不变，这时哪条曲线继续上升，就能指明下一轮该从哪里查起。

## 附录 A　符号表

| 符号 | 本文含义 |
| --- | --- |
| `T`、`N` | 本次调用的查询行数、从空前缀开始的提示总长度 |
| `t`、`L` | 请求内从 0 开始的查询位置、包含当前位置的可见长度 |
| `b`、`B`、`r` | 组号、可见完整组数、未满组的尾部长度 |
| `groups[t]`、`S[t]`、`M(L)` | 入选组集合、入选位置集合、有效位置数 |
| `a`、`h`、`g` | 索引查询头、主查询头、主 KV 头 |
| `m`、`ℓ`、`u` | 行最大值、相对该最大值的指数和、未归一化的输出向量 |

## 附录 B　参考资料与源码入口

| 阅读目的 | 资料 |
| --- | --- |
| 核对模型与混合层布局 | [Qwen 官方模型卡][card]、[config.json][cfg]、[Hugging Face 架构解读][blog] |
| 理解压缩索引的来历 | [Qwen3.8-Next 技术报告，第 2.1.2 节][paper]，重点看[图 3][paperfig3]、式 (12) 至 (16) 和式 (19) |
| 核对投影、位置编码与掩码 | Transformers v5.27.1 的 [Qwen4 MoE 实现][hf] 和 [masking_utils.py][mask] |
| 追踪上游推理 | vLLM [模型入口][vmodel]、[索引器][vi]、[分页选组][vselect]、[主注意力][vattn]、[参考测试][vtest] |
| 追踪昇腾推理 | vLLM-Ascend [适配指南][aguide]、[索引器][ali]、[请求分派][adispatch]、[Union GBSA][aunion]、[普通 GBSA][agbsa] |
| 比较分块与归约方法 | [FlashAttention 论文][fa]、[昇腾设备规格][hw]、[FlashMLA 昇腾 prefill 设计说明][mla]。最后一篇讨论另一种稀疏注意力实现，可借鉴其流水分析方法 |

[card]: https://huggingface.co/Qwen/Qwen4-35B-A3B
[cfg]: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json
[blog]: https://huggingface.co/blog/qwen4
[paper]: https://arxiv.org/html/2608.30320v1
[hf]: https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
[mask]: https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/masking_utils.py
[vroot]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/models/qwen4_exp/__init__.py
[vconfig]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/transformers_utils/config.py
[expconfig]: https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_exp/configuration_qwen4_exp.py
[vreg]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/model_executor/models/registry.py
[vmodel]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/models/qwen4_exp/nvidia/model.py
[vq]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/models/qwen4_exp/nvidia/qsa.py
[vi]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/models/qwen4_exp/nvidia/qsa_indexer.py
[vattn]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/models/qwen4_exp/nvidia/ops/qsa.py
[vmeta]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/models/qwen4_exp/common/qsa_indexer.py
[vselect]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
[shortpr]: https://github.com/vllm-project/vllm/pull/74920
[vtest]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/tests/models/qwen4_exp/test_qsa_reference.py
[aroot]: https://github.com/vllm-project/vllm-ascend/blob/3e8cd459722f380731824360f901be066034c05b/vllm_ascend/models/qwen4_exp/model.py
[aguide]: https://github.com/vllm-project/vllm-ascend/blob/3e8cd459722f380731824360f901be066034c05b/docs/source/tutorials/models/Qwen4-35B-A3B.md
[ali]: https://github.com/vllm-project/vllm-ascend/blob/3e8cd459722f380731824360f901be066034c05b/vllm_ascend/models/qwen4_exp/lightning_indexer.py
[apack]: https://github.com/vllm-project/vllm-ascend/blob/3e8cd459722f380731824360f901be066034c05b/vllm_ascend/ops/triton/qwen4_exp/qsa.py
[adispatch]: https://github.com/vllm-project/vllm-ascend/blob/3e8cd459722f380731824360f901be066034c05b/vllm_ascend/models/qwen4_exp/attention_dispatch.py
[aq]: https://github.com/vllm-project/vllm-ascend/blob/3e8cd459722f380731824360f901be066034c05b/vllm_ascend/models/qwen4_exp/qsa.py
[agbsa]: https://github.com/vllm-project/vllm-ascend/blob/3e8cd459722f380731824360f901be066034c05b/vllm_ascend/models/qwen4_exp/gbsa.py
[aprep]: https://github.com/vllm-project/vllm-ascend/blob/3e8cd459722f380731824360f901be066034c05b/vllm_ascend/ops/triton/qwen4_exp/gbsa_input_preparation.py
[aunion]: https://github.com/vllm-project/vllm-ascend/blob/3e8cd459722f380731824360f901be066034c05b/vllm_ascend/models/qwen4_exp/gbsa_union.py
[aold]: https://github.com/vllm-project/vllm-ascend/blob/9649d5a76209159b773a46275c95ea743e44beb7/vllm_ascend/models/qwen4_exp/attention_dispatch.py
[hw]: https://cannbot-dsl.gitcode.com/zh/guide/hardware-specifications.html
[fa]: https://arxiv.org/abs/2205.14135
[mla]: https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20260930-ascend-prefill-deep-dive-zh.md
[paperfig1]: https://arxiv.org/pdf/2608.30320v1#page=2
[paperfig3]: https://arxiv.org/pdf/2608.30320v1#page=5
[hfcfg]: https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py
[topk]: https://docs.pytorch.org/docs/2.16/generated/torch.topk.html
[coop]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/csrc/attention/dsa/topk/cooperative_topk.cuh#L542-L572
[acap]: https://github.com/vllm-project/vllm-ascend/blob/3e8cd459722f380731824360f901be066034c05b/vllm_ascend/models/qwen4_exp/capabilities.py
[cannunion]: https://raw.gitcode.com/cann/ops-nn/raw/master/index/union_sparse_gen/docs/aclnnUnionSparseGen.md
[alayout]: https://github.com/vllm-project/vllm-ascend/blob/3e8cd459722f380731824360f901be066034c05b/vllm_ascend/ops/triton/qwen4_exp/qsa_layout.py
[amix]: https://cannbot-dsl.gitcode.com/zh/guide/cube-and-mix.html
[hwcores]: https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13
[hwmix]: https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=22
[hwmem]: https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=25
[tsel]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/tests/models/qwen4_exp/test_qsa_reference.py#L1798-L2018
[texp]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/tests/models/qwen4_exp/test_qsa_reference.py#L2021-L2042
[tmain]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/tests/models/qwen4_exp/test_qsa_reference.py#L2045-L2219
[vmath]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L92-L380
[vlaunch]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L880-L1006
[vsm]: https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L628-L737
