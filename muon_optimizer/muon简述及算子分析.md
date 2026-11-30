# Muon 简述及算子分析

> 从动量到正交更新：V4 主优化器的参数更新与 Newton-Schulz 正交化
>
> 实现设计版 · 2026-11-27

---

> **摘要**
>
> Muon 是面向二维权重矩阵的优化器。它只保留一份动量，把动量梯度做 Newton-Schulz 近似正交化，再用这个"各奇异方向等权"的更新去更新参数。与 AdamW 的逐元素二阶矩相比，Muon 的状态更小，但每步多出一条 5 步、共 15 次矩阵乘的链。本文先说明 Muon 想解决什么问题、正交化在数学上是什么，再拆开两个算法步骤：Newton-Schulz 正交化负责矩阵正交化，Muon 参数更新负责动量、缩放、权重衰减和参数写回；并说明它们如何由 CANN 已有的 `MatMul`、`Muls`、`Add`、`ReduceSum`、`ApplyMomentum`、`ApplyAdamW` 等算子组合而成。文中给出算法、代价模型、Ascend 上的分核/分块/精度设计、TP/ZeRO 下的分布式语义，以及正确性与性能验收清单。本任务尚未开发专用融合算子，本文不引入新的算子名；性能数字标注为待测，数值结论来自可复算的小规模模拟，不冒充设备实测。

**关键词：** Muon；Newton-Schulz；正交化；优化器；Ascend

> **阅读说明**
>
> 本文面向 V4 训练主优化器 Muon 的两个算法步骤。术语：`W` 参数矩阵，`G` 梯度，`M` 动量缓冲，`m×n` 表示 m 行 n 列，`σ` 奇异值，`m' = min(m,n)`。算法基准取公开的 Keller Jordan 参考实现与 Moonlight/Kimi K2 的工程约定；不同实现的正负号、动量归一化和缩放约定有差异，文中会注明。公开框架（PyTorch、MindSpeed 等）已有 Muon/NS 实现，但本任务尚未开发专用算子；文中不发明新的算子名，实现路径一律落到 CANN 已有的优化器算子和基础数学算子上，设计也不是对某个仓库的逐行复刻。性能部分只给公式与待测项，不虚构上板数字；数值图由 NumPy 模拟生成，不是设备实测。
>
> 范围：本文覆盖两个算法步骤及其依赖关系——Newton-Schulz 正交化是 Muon 的核心子步骤，Muon 参数更新是外层更新；不展开训练框架的完整优化器实现（参数分组、checkpoint、梯度裁剪等）。

## 一、引子：优化器在训练链路中的位置

训练一步可以粗分为前向、反向、优化器更新三段。前向和反向决定算子的计算图，优化器不在这个图里，但它每步都要跑，而且持有与参数量同阶的状态。对大模型来说，优化器既是显存大户，也是训练稳定性的最后一道闸门。

![图1 训练一步中的优化器位置与参数路由](assets/fig1_training_path.png)

*图1 训练一步中的优化器位置与参数路由（示意）。Muon 只处理 2D 隐藏层矩阵，动量复用 `ApplyMomentum`，NS 由 `MatMul` 等组合；embedding、LM head、norm、bias 走 `ApplyAdamW`。*

以一个 7168×18432 的 MLP 矩阵为例：一步 Muon 先更新动量，再对这个矩阵跑 5 步 Newton-Schulz，最后缩放、加 weight decay 写回。和 AdamW 相比，它少了一份二阶矩状态，但多了一条 15 次 GEMM 的链（5 步 × 3 次矩阵乘，未融合）。这条链就是 Newton-Schulz 正交化步骤要解决的问题；外层的动量、缩放和写回是 Muon 参数更新步骤。实现上，它们可以分别落到 CANN 已有的 `MatMul` 链和 `ApplyMomentum` / `ApplyAdamW` 上（见第六节）。

AdamW 把每个参数元素当成独立标量：一阶矩、二阶矩、逐元素归一化。Muon 换了一个视角：把二维权重看成一个矩阵，先对动量做正交化，再更新。这个视角的代价是每步要做若干次矩阵乘法；收益是更新方向在谱意义上更"均匀"，并且只需要一份动量状态。

一个常见的误解是"Muon 把权重正交化"。不是。Muon 正交化的是**更新量**（动量梯度），权重本身并不正交；正交化也不改变参数的形状或分解。

## 二、从 AdamW 到 Muon

### 2.1 AdamW 的逐元素视角

AdamW 对每个元素维护一阶矩和二阶矩：

```text
M_t = β1 M_{t-1} + (1-β1) G_t
V_t = β2 V_{t-1} + (1-β2) G_t^2
m̂_t = M_t / (1-β1^t)、v̂_t = V_t / (1-β2^t)   # 偏差修正，实现中通常保留
Δ_t = m̂_t / (sqrt(v̂_t) + ε)
W_t = W_{t-1} - η (Δ_t + λ W_{t-1})
```

每个元素独立归一化，更新幅度大致落在 1 附近；矩阵的奇异值结构、行列相关性都不进入更新设计。状态是两份（`M`、`V`）；按元素字节算，fp32 状态是 bf16 参数的 4 倍，是 fp32 参数的 2 倍。

### 2.2 Muon 的矩阵视角

Muon 只保留一份动量，然后对动量矩阵做近似正交化：

```text
M_t = β M_{t-1} + (1-β) G_t
D_t = β M_t + (1-β) G_t          # Nesterov 约定之一
O_t ≈ polar(D_t) = U V^T         # 其中 D_t = U Σ V^T
W_t = W_{t-1} - η (s · O_t + λ W_{t-1})
```

`polar(D)` 是 `D` 的极因子：保留左右奇异向量 `U`、`V`，把所有奇异值替换成 1。于是更新的每个奇异方向等权，条件数为 1（理想情况）。`s` 是形状相关的缩放，下一节展开。

适用对象是二维隐藏层矩阵：注意力投影、MLP 的 up/gate/down、MoE 的专家矩阵。embedding、LM head、norm、bias 等仍走 AdamW。参数路由是框架层的职责；Muon 路径只拿到被分到的那组矩阵。

Kimi K2 在 Muon 上加了 QK-clip（MuonClip），在优化器步后按注意力头缩放 Q/K，抑制大模型训练中的 logit 爆炸。这是训练稳定性补丁，不属于 Newton-Schulz 正交化或 Muon 参数更新的核心语义，但说明 Muon 在超大模型上通常不是"原样照搬"。

### 2.3 为什么正交化：谱范数下的最速下降

把更新看成在某个范数球内最大化一阶下降量：

```text
max_{‖Δ‖ ≤ 1} ⟨G, Δ⟩
```

选不同的范数，得到不同的更新：

| 范数 | 最优更新 | 对应方法 |
|---|---|---|
| Frobenius / ℓ2 | `G / ‖G‖_F` | 朴素梯度下降 |
| ℓ∞（逐坐标） | `sign(G)` | Adam 类逐元素归一化（近似） |
| 谱范数 / ℓ2 算子范数 | `U V^T` | Muon |

对 `G = U Σ V^T`，由 von Neumann 迹不等式，`⟨G, Δ⟩` 在 `‖Δ‖₂ ≤ 1` 下的最大值是 `Σσ_i`，取到于 `Δ = U V^T`。所以"谱范数下的最速下降"正好是极因子。这个视角把 Muon 和 AdamW 的差异说清楚了：AdamW 在坐标空间做对角预条件，Muon 在谱空间做等权。

满秩时，`U V^T` 还是 Frobenius 范数下离 `G` 最近的 正交矩阵（Procrustes 问题的解）。它保留了 `G` 的奇异向量，只改奇异值；这不是"把梯度变白"，也不是对参数做正交化。

![图2 AdamW 的逐元素几何与 Muon 的谱几何](assets/fig2_adam_vs_muon.png)

*图2 AdamW 的逐元素几何与 Muon 的谱几何（示意）。AdamW 把每个坐标的更新幅度拉平；Muon 保留 U、V，把奇异值拉平。*

### 2.4 与 AdamW 的对照

| 维度 | AdamW | Muon |
|---|---|---|
| 状态 | 一阶矩 + 二阶矩（2 份） | 动量（1 份） |
| 更新 | 逐元素 `M/(sqrt(V)+ε)` | 矩阵极因子 `U V^T` |
| 主要代价 | 访存（读写状态） | 计算（5 步 × 3 次 GEMM 链） |
| 适用参数 | 全部 | 2D 隐藏层矩阵；其余仍用 AdamW |
| 形状影响 | 逐元素，与矩阵形状无关 | 更新 RMS 随形状变化，需要缩放 |
| 分布式 | 状态可 ZeRO 切分 | 正交化是全局操作，切分后需要额外通信或近似 |
| 调参 | β1、β2、ε、lr、wd | β、nesterov、lr、wd、NS 步数/系数、scale |

## 三、Muon 的算法定义

### 3.1 动量与 Nesterov

公开实现有两套等价但写法不同的约定：

- **EMA 约定**（Keller Jordan 参考实现）：`M ← βM + (1−β)G`，Nesterov 方向 `D = βM + (1−β)G`。
- **经典动量约定**（Moonlight / Kimi K2 等）：`M ← βM + G`，Nesterov 方向 `D = G + βM`。

两者只差一个正的常数因子 `(1−β)`：`M_EMA = (1−β)·M_classic`、`D_EMA = (1−β)·D_classic`。由于 NS 先按 Frobenius 范数归一化，这个正因子在输出 `O` 上会被约掉，**最终参数更新相同**；差别只体现在动量缓冲的存储值（影响 checkpoint 兼容，比值 `1/(1−β)`）和归一化中 `eps` 的相对大小。组合路径仍必须明确自己用哪一套，否则状态对不上。`nesterov=False` 时，`D` 直接取动量缓冲。

### 3.2 正交化

```text
D = U Σ V^T
O = U V^T
```

理想极因子要求 `D` 满秩；秩亏时 `O` 是部分等距矩阵，不是方阵意义上的正交矩阵。Muon 不要求 `D` 满秩，NS 迭代对秩亏输入也有定义，只是输出不再是严格的 正交矩阵。

### 3.3 缩放：让更新 RMS 与形状无关

理想 `O` 有 `r = min(m,n)` 个奇异值 1，因此

```text
‖O‖_F^2 = r
RMS(O) = sqrt(r/(mn)) = 1/sqrt(max(m,n))
```

也就是说，矩阵越长，正交化更新的 RMS 越小；如果不缩放，同一学习率在不同形状上的有效步长会差一个 `sqrt(max(m,n))`。两种常见做法：

- **Moonlight**：`s = 0.2 · sqrt(max(m,n))`，把 RMS 校准到约 0.2，与 AdamW 的经验更新 RMS（约 0.2–0.4）对齐；
- **Keller Jordan 参考实现**：`s = sqrt(max(1, m/n))`，配合单独调过的学习率（如 0.02）。

两者不是同一个常数约定，不能混用学习率。组合路径应把 `scale_mode` 和常数参数化，而不是写死。NS5 的输出只是近似正交，实际 RMS 会偏离这个值；缩放常数是经验校准，不是精确等式。

### 3.4 权重衰减与参数更新

```text
W ← W (1 − η λ) − η · s · O
```

等价于 `W ← W − η(s·O + λW)`。权重衰减是解耦的，不参与正交化；Moonlight 特别强调加 weight decay 对 bf16 大模型训练的必要性：没有它，权重和层输出的 RMS 会持续增长，最终可能超出 bf16 范围。

### 3.5 参数分组

| 参数 | 优化器 | 原因 |
|---|---|---|
| 2D 隐藏层矩阵（QKV、O、MLP、专家） | Muon | 谱几何有意义；矩阵足够大，GEMM 效率高 |
| Embedding / LM head | AdamW | 行是离散 token/词表，谱几何的假设不成立；更新稀疏 |
| Norm、bias、1D 参数 | AdamW | 不是矩阵；没有谱结构 |
| Router / gate（如 MoE） | 通常 AdamW 或单独处理 | 形状小、语义特殊；以模型实现为准 |

框架层做路由；正交化步骤和参数更新步骤不应内置"这是第几层"的知识。MoE 的专家权重可能是 3D（`[num_experts, m, n]`），需要明确是**逐专家**正交化，还是把专家维展平成一个 2D 矩阵。公开实现里两种都有，语义不同，不能默认。

### 3.6 伪代码

```python
for W in muon_params:                 # 已按参数组路由
    G = W.grad
    M = beta * M + (1 - beta) * G      # 或经典动量约定
    D = beta * M + (1 - beta) * G if nesterov else M
    O = ns5(D.view(m, n))          # 逻辑步骤，不是新算子；由 MatMul/Muls/Add 组合
    s = scale(m, n)                    # 0.2*sqrt(max(m,n)) 或 sqrt(max(1,m/n))
    W.mul_(1 - lr * wd)
    W.add_(O, alpha=-lr * s)
```

## 四、正交化到底做了什么

### 4.1 SVD 视角

![图3 极分解保留奇异向量，只把奇异值替换成 1](assets/fig3_polar.png)

*图3 极分解保留奇异向量，只把奇异值替换成 1（示意）。Muon 正交化的是更新量，不是权重 W。*

`O = U V^T` 与 `D` 有相同的 `U`、`V`，因此更新仍然落在原来的奇异方向上；变化的是各方向的幅度。原来占主导的奇异方向被压到 1，原来很小的方向被抬到 1（这是理想极因子；NS5 对小 `σ` 只能部分抬高，见 5.3）。对训练来说，这相当于给所有方向相同的话语权。

### 4.2 三个常见误解

1. **"Muon 把权重正交化"**：不是。正交化的是动量/更新量；`W` 本身没有正交约束。
2. **"正交化等于把梯度变白"**：不是。白化会做 `Σ^{-1/2}` 之类的协方差归一化；极因子只改更新矩阵的奇异值，不涉及参数的协方差，也不改变 `U`、`V`。
3. **"正交化后更新就是严格正交矩阵"**：不是。NS5 是近似；下面第五节会给出数值带。

### 4.3 代价与收益

收益侧：更新谱被压平，主导方向不会因为少数大奇异值而"吃掉"整个步长；状态只有一份动量，显存比 AdamW 小；公开工作报告了约 2× 的计算效率（Moonlight），但这是端到端训练结论，不是单算子结论。

代价侧：每步多出 5 步、15 次矩阵乘的链；正交化是全局操作，分布式下比逐元素优化器更难切；NS 的近似带和 bf16 精度需要单独验收。

## 五、Newton-Schulz 迭代

### 5.1 为什么不用 SVD

直接做 SVD 或 QR 在加速器上不划算：分解的并行度低、访存不规则，而且每步都要重算。NS 只用矩阵乘法和逐元素运算，形状规整，适合 Cube/GEMM；代价是它只给出近似极因子。

### 5.2 迭代公式

先把输入按 Frobenius 范数归一化，保证谱范数不超过 1：

```text
X_0 = D / (‖D‖_F + ε)
```

然后迭代（`k = 0..steps-1`）：

```text
A_k = X_k X_k^T
X_{k+1} = a X_k + (b A_k + c A_k^2) X_k
```

Muon 参考实现的五阶系数是：

```text
(a, b, c) = (3.4445, −4.7750, 2.0315)
```

若 `m > n`，先转置，让 `A_k` 是 `m'×m'`（`m' = min(m,n)`），迭代完再转置回。对 `X = U Σ V^T`，迭代作用在每个奇异值上：

```text
σ ← aσ + bσ^3 + cσ^5 =: p(σ)
```

所以 NS 是对奇异值做五次多项式迭代，`U`、`V` 不变。

![图4 Newton-Schulz 的数据流](assets/fig4_ns_flow.png)

*图4 Newton-Schulz 的数据流（示意）。每步是三次 `MatMul`（`XX^T`、`A^2`、`BX`）加 `Muls`/`Add` 逐元素多项式；5 步是 Muon 的默认值。*

### 5.3 它并不收敛到严格正交

这是实现和验收时最容易踩的坑。把 `p` 迭代 5 次得到 `p^5`，在 `σ ∈ [0.01, 1]` 上，`p^5(σ)` 大致落在 `[0.68, 1.13]`，不是恒等于 1；`σ` 很小时，映射甚至可能停在接近 0 的值。这个带只描述输入谱落在 `[0.01, 1]` 的情形：按 Frobenius 范数归一化后，`σ_max` 往往只有 `1/sqrt(m')` 量级（4096 维随机矩阵约 0.03），更小的 `σ` 会被压到带下（如 `p^5(1e-3) ≈ 0.47`），所以真实输出的谱比这个带更分散。也就是说，NS5 的输出是"近似正交"，不是"正交"。

![图5 单步映射与五步映射的数值模拟](assets/fig5_ns_band.png)

*图5 单步映射 `p(σ)` 与五步映射 `p^5(σ)` 的数值模拟。输入 `σ` 在 `[0.01, 1]` 时，五步后大多落入约 `[0.68, 1.13]` 的带内；`σ < 0.01` 时映射会跳出带外（更小的 `σ` 落到带下）。数据由 NumPy 复算，不是设备实测。*

因此：

- 不要用"与 SVD 极因子的误差 < 1e-3"这种容差去验收 NS5；它本来就不收敛到那个精度。
- 正确性应分成两层：与**同一套 NS5 递推**的 fp64/CPU 参考对拍（紧容差），以及把"与理想极因子的距离"作为质量指标单独报告（不作为通过/失败门槛，除非规格另有要求）。
- 步数、系数和输入谱都会影响误差带。固定系数的 Keller 五阶在 5 步附近是经验甜点；继续迭代同一组系数，误差带不一定变窄（数值模拟里 `p^6`、`p^10` 的 RMS 偏差并不比 `p^5` 小）。要更接近 1，需要重新设计每一步的系数（Polar Express）或换更高阶的多项式，而不是简单把 5 改成 10。

### 5.4 归一化、转置与零矩阵

- 归一化用 Frobenius 范数，而不是谱范数：`‖D‖₂ ≤ ‖D‖_F`，所以 `σ_max ≤ 1`，成本只是一次 reduction。系数是对 `[0,1]` 调的，省掉归一化会让迭代进入不稳定区（`σ>1` 时多项式不再保证收敛）。
- 转置的目的不是数学需要，而是让中间 Gram 矩阵落在短边：`A` 是 `m'×m'`，`m' = min(m,n)`；对 `7168×18432` 的 MLP 矩阵，Gram 是 `7168^2`，比 `18432^2` 小得多。
- `D` 全零或范数极小时，`ε` 防止除零；输出接近零矩阵。这个语义要和框架对齐：是返回零，还是报错？

### 5.5 步数、系数与 Gram 变体

`steps=5` 是 Muon 的默认。要注意：对固定系数，"步数越多越接近 1"并不成立——Keller 五阶的复合映射很快进入一个稳定带，继续乘同一个多项式不会单调收敛；每步都是 GEMM，成本线性增长。要提升精度，通常是重新优化每一步的系数（Polar Express），而不是单纯加步数。系数可以来自：

- **Keller 五阶**：`(3.4445, −4.7750, 2.0315)`，固定系数，5 步；
- **Polar Express**：每步一组系数，离线优化，目标是在相同步数下最小化最坏误差；
- **自定义**：研究或复现实验用，系数应以 `[steps, 3]` 的形式参数化传入。

矩形矩阵还有一个变体：当长边远大于短边时，可以在较小的 Gram 矩阵 `X X^T` 上维护迭代，周期性从 `X` 重算 Gram 以限制舍入误差。公开的 Ascend 实现（MindSpeed-MM）在长边超过短边 1.5×（`2*long > 3*short`）、且步数为 5 或 10 时走这类 Gram 路径：短边 Gram 用 FP16 计算、FP32 累加求和，5 步的重算区间是 `[0,2)`、`[2,5)`；它默认使用 Polar Express 系数预设，而不是 Keller 五阶。具体阈值和精度策略以该实现为准，本文不把它当作唯一方案。

### 5.6 精度与数值边界

| 项 | 建议 | 说明 |
|---|---|---|
| 归一化范数 | fp32 reduction | bf16 直接求范数误差大，影响 `σ` 的起点 |
| 矩阵乘 | bf16 输入 / fp32 累加 | Cube 的 L0C 用 fp32；是否允许 bf16 累加要实测 |
| 多项式系数 | fp32 | `bA + cA^2` 在 fp32 中算，再转回计算 dtype |
| 状态 dtype | fp32 动量（推荐） | bf16 动量会累积舍入误差；代价是状态显存相对 bf16 翻倍 |
| 更新 dtype | fp32 中间，写回参数 dtype | `W(1−ηλ) − ηsO` 在 bf16 中算会掉精度 |
| 零/极小范数 | `ε` 保护 | 语义与框架对齐 |
| NaN/Inf | 不静默 clamp | 优化器不应吞掉异常；由上层决定是否跳过 |

NS 本身不会让数值爆炸：归一化后 `σ ≤ 1`，`A` 的元素有界，5 步输出的大部分奇异值在 1 附近（小 `σ` 例外）。真正的风险在 bf16 的舍入和 Gram 中间矩阵的累积误差，以及分布式下不同归约顺序带来的差异。

## 六、两个步骤如何落到已有算子

### 6.1 职责边界

| 步骤 | 职责 | 可复用的已有算子 | 状态/瓶颈 |
|---|---|---|---|
| Newton-Schulz 正交化 | 归一化、转置、5 步迭代 | `MatMul`、`Muls`、`Add`、`ReduceSum`、`Sqrt`、`RealDiv`、`Transpose`、`Cast` | 无状态；`MatMul` 计算、Gram 中间矩阵访存 |
| Muon 参数更新 | 动量、Nesterov、调用 NS、缩放、weight decay、写回 W | `ApplyMomentum` / `FusedMulApplyMomentum`、`Muls`、`Axpy`、`Add`、`Sub`；非 Muon 参数用 `ApplyAdamW` | 有状态（动量）；`Muls`/`Axpy` 访存、与 NS 的衔接 |

这样切分的原因：CANN 没有 Muon/Newton-Schulz 的专用算子，但有完整的优化器算子和基础数学算子。先把 NS 写成 `MatMul` 链，参数更新复用 `ApplyMomentum` / `ApplyAdamW`，可以在不新增算子名的情况下跑通；如果后续 profile 证明融合有价值，再评估是否值得写专用 kernel。

补充一点：`vllm-ascend` 侧的自定义算子走 `torch.ops._C_ascend` / `npu_*` 注册（如 `npu_rms_norm`、`npu_swiglu`），但该仓库当前是推理侧，没有优化器算子；训练侧的 Muon 更新应复用 CANN 的 `ApplyMomentum` / `ApplyAdamW`，NS 用 `MatMul` 等基础算子组合，不需要在 `vllm-ascend` 里新增一个 Muon 专用算子名。

### 6.2 组合方案

下面给出两条组合链。算子名均为 CANN 已注册的算子；第 3.6 节伪代码里的 `ns5` 只是逻辑步骤的占位，不是新算子。

**Newton-Schulz 正交化**

| 数学 | 组合 | 说明 |
|---|---|---|
| `norm² = ‖D‖_F²` | `ReduceSum(D*D)` | 先 `Mul(D,D)` 求平方 |
| `X0 = D/(sqrt(norm²)+ε)` | `Sqrt` + `Add` + `RealDiv` | 标量；也可用 `Rsqrt` |
| `X^T`（m>n） | `Transpose` | 让 Gram 落在短边 |
| `A = X X^T` | `MatMul(X, X, transpose_x2=True)` | 对称积；底层可评估 SYRK |
| `A²` | `MatMul(A, A)` | A 对称；底层可评估 SYRK |
| `B = bA + cA²` | `Muls(A,b)` + `Muls(A²,c)` + `Add` | 系数用标量 |
| `X' = aX + B X` | `Muls(X,a)` + `MatMul(B,X)` + `Add` | 也可用 `Axpy` |
| `O` 转置回 | `Transpose` | 与输入转置对应 |

**Muon 参数更新**

| 数学 | 组合 | 说明 |
|---|---|---|
| `M ← βM + G` | `ApplyMomentum(lr=0)`；或 `Muls(M,β) + Add(G)` | 经典动量约定；`lr=0` 只更新 `accum`，不改 `var` |
| `M ← βM + (1−β)G` | `Muls(G,1−β)` + `ApplyMomentum(lr=0)`；或 `Muls(M,β) + Muls(G,1−β) + Add` | EMA 约定；`(1−β)` 也可以吸收到 lr |
| `D = G + βM` | `Muls(M,β) + Add(G)` | 显式组合，避免依赖融合算子的内部 Nesterov 方向；`M` 用上一行更新后的动量 |
| `O = NS(D)` | 上面的 NS 组合 | |
| `W ← W(1−ηλ) − ηsO` | `Muls(W,1−ηλ)` + `Muls(O,ηs)` + `Sub` / `Axpy` | 可原地写回（输出复用输入缓冲） |
| 非 Muon 参数 | `ApplyAdamW` / `ApplyAdamWV2` | embedding、head、norm、bias |

注意：`ApplyMomentum` / `FusedMulApplyMomentum` 是"动量 + 参数更新"的融合算子，会同时修改 `var`。Muon 的参数更新要用正交化后的方向，不能先用原始动量写一次 `W`。所以复用它们时，要么把 `lr` 设为 0（只更新 `accum`，不改变 `var`），要么直接用 `Muls` / `Add` 更新动量缓冲；`D` 也建议显式组合：经典约定是 `Muls(M,β) + Add(G)`，EMA 约定是 `Muls(M,β) + Muls(G,1−β) + Add`。这样会多几个 Vector 算子，但语义清楚，不会把"动量更新"和"参数更新"混在一次融合里。`lr=0` 在数值上安全，但部分实现仍会把 `var` 读一遍/写一遍；如果不是零开销，直接用 `Muls` / `Add` 更新动量缓冲更干净。

`ApplyMomentum` 的语义是 `accum = accum*momentum + grad`；`use_nesterov=True` 时 `var -= lr*(grad + accum*momentum)`。如果参考实现用 EMA（`M = βM+(1−β)G`），要先给 `G` 乘 `(1−β)`，或把 `(1−β)` 吸收到 lr；两种写法等价，但组合路径上必须写清。`FusedMulApplyMomentum` 的 `accum = accum*momentum + x1*x2` 可以把梯度缩放和动量更新融合，但同样会更新 `var`。

版本提醒：`ApplyMomentum` 是稳定的训练算子；`FusedMulApplyMomentum` 在部分 CANN 版本中标为 experimental，`ApplyAdamW` / `ApplyAdamWV2` 也在 `experiment_ops.h` 中声明。落地前先核对所用 CANN 版本的算子状态、dtype 约束和是否支持原地更新。

几个约定要在第一版就定死，后面很难改：

- `momentum_convention`：经典动量还是 EMA；对应 `ApplyMomentum` 的输入和 `Muls` 的位置。
- `scale_mode`：`0.2·sqrt(max(m,n))` 还是 `sqrt(max(1,m/n))`；学习率是和它绑定的，缩放用 `Muls`。
- 状态 dtype：bf16 计算、fp32 状态是推荐起点；用 `Cast` 在两种 dtype 之间转换。
- 别名与原地：`ApplyMomentum` 的 `var` / `accum` 是可变输入；NS 的 `MatMul` 输出、`Transpose` 缓冲、`ApplyMomentum` 的输入可能复用同一块 GM。分布式下别名会影响通信缓冲的复用。
- `steps=0` 的语义：建议定义为"只归一化、不正交化"，或直接拒绝；不要留一个未定义行为。

### 6.3 三种融合方式

![图6 两个步骤的边界、组合链与三种融合方式](assets/fig6_operator_split.png)

*图6 两个步骤的边界、组合链与三种融合方式（示意）。(a) 分开调用；(b) NS 最后一步融合 epilogue；(c) 全融合。*

| 方案 | 内容 | 优点 | 代价 | 建议 |
|---|---|---|---|---|
| (a) 分开调用 | NS 组合写 `O` 到 GM，更新步骤读 `O` | 简单、可复用、可对拍 | `O` 往返 `2mn` + 一次 launch | 第一版 |
| (b) NS + epilogue | 最后一步 `MatMul` 的输出直接做 `Muls`/`Axpy`/写 W | 省 `O` 往返和一次 launch | NS 与 W 布局耦合；难复用 | 第二版，按热点做 |
| (c) 全融合 | `ApplyMomentum` + NS + 写回一个 kernel | 最少 launch/往返 | 5 次跨核同步；复杂、风险高 | 只在小矩阵/持久核场景评估 |

融合不改变数学，只改变中间结果在哪里停留。先保证 (a) 的语义和可测性，再根据 profile 决定是否做 (b)。(c) 的收益主要来自 launch 和往返，只有在矩阵小到 launch 占比很高、且能安全实现跨核同步时才值得。

## 七、Ascend 上的算子设计

### 7.1 计算图与数据流

![图7 Ascend 上的数据流与三种同步策略](assets/fig7_ascend_tiling.png)

*图7 Ascend 上的数据流与三种同步策略（示意）。大矩阵走分块 `MatMul` + 逐迭代同步；小矩阵可以一核吃下整个矩阵；图中算子均为 CANN 已有算子。*

一次 NS 的数据流可以写成：

```text
GM: D
  → ReduceSum + Sqrt + RealDiv：归一化
  → Transpose：可选，m>n 时
  → for k in 1..5:
        MatMul：A = X X^T
        MatMul：A2 = A A
        Muls + Add：B = bA + cA2
        MatMul + Muls + Add：X = aX + B X
  → Transpose：转置回
  → GM: O
```

Muon 参数更新的数据流：

```text
GM: G, M, W
  → ApplyMomentum(lr=0) / Muls+Add：M、Nesterov
  → NS 组合（上面的 MatMul 链）
  → Muls + Sub/Axpy：W = W(1−ηλ) − ηsO
  → GM: W, M
```

非 Muon 参数（embedding、head、norm、bias）走 `ApplyAdamW` / `ApplyAdamWV2`，不进入 NS 组合。

### 7.2 分核与 tiling

矩阵的形状决定策略。按短边 `m'` 和长边 `n'` 分档：

| 形状 | 典型来源 | 中间 Gram | 策略 |
|---|---|---|---|
| 方阵/近方阵（`m' ≈ n'`，几千） | QKV、O、MLP | `m'^2` 很大 | 分块 GEMM，多核；逐迭代同步 |
| 长矩形（`n' ≫ m'`，如 7168×18432） | MLP up/gate | `m'^2` 仍大 | 先转置；分块；可评估 Gram 维护变体 |
| 专家矩阵（几百到几千） | MoE | `m'^2` 可能进 L2 | 矩阵级并行；一核一矩阵或一组核一矩阵 |
| 小矩阵（`m'` 很小，如 128） | per-head / 小专家 | `m'^2` 可进 UB | 一核吃下；重点降 launch |

大矩阵的每个 `MatMul` 都要按 `M×N×K` 分块：`M/N` 分到多核，`K` 在核内累加；`A`、`B` 的 tile 放 L1，`L0A/L0B` 放更小的 tile，`L0C` 用 fp32 累加。`A` 是 `m'×m'`，对 4096 方阵是 16M 元素（bf16 约 32MB），通常放不进 UB，必须在 GM/L2 中物化；这是 NS 和逐元素优化器最大的结构差异。

`X X^T` 和 `A^2` 都是对称积，如果后端提供 SYRK 类实现可以只算一半；Ascend 950PR/950DT 上公开实现（MindSpeed-MM 的 `kernels.py`）已经有 CATLASS SYRK 路径，其余情况仍用 `MatMul` 分块。是否启用取决于后端、dtype 和形状（该实现按短边行数、列数和 batch 设阈值），不能假设一定更快。

### 7.3 迭代间的同步

NS 的 5 步是严格串行的：第 `k+1` 步要读第 `k` 步的完整 `X`。如果单个 GEMM 已经跨核分块，那么每步之间就需要一次全局同步。三种做法：

1. **kernel-per-iteration**：每次迭代一个 kernel（或每次 GEMM 一个 kernel），用 launch 边界天然同步。实现简单，和现有 MatMul 算子兼容；代价是 5 次（甚至 15 次）launch 开销。大矩阵的 GEMM 时间远大于 launch，这是推荐的起步方案。
2. **persistent + 全局屏障**：一个 kernel 内跑完 5 步，用 workspace 原子计数或 AscendC 同步做全局屏障。省 launch，但需要处理死锁、在途 DMA、屏障前后的缓存一致性；TileLang 没有可用的网格栅栏，必须确认后端能力。
3. **one matrix per core**：矩阵小到能放进一个核的 UB/L1 时，一个核吃下整个 NS，矩阵之间并行，不需要核内屏障。适合专家矩阵和小形状；大矩阵放不下。

选择顺序：先看矩阵能否单核容纳；不能，就在多次 launch 和持久核之间按形状分档。不要为了"少 launch"强行做全局屏障，除非 profile 证明 launch 是主要成本。

### 7.4 片上缓冲与工作区

大矩阵的 workspace 至少包括：

- `A`：`m'×m'`，每步复用；可以 ping-pong 两份以避免读写竞争；
- `X`：`m'×n'`，至少两份（当前/下一份）；如果 GEMM 直接累加到 `X`，需要确认别名安全；
- `B`：`m'×n'` 或按 tile 临时；可以和 `A^2` 共用缓冲；
- 转置/归一化的临时缓冲；归约的标量。

小矩阵可以把 `X`、`A`、`B` 全部放进 UB/L1，省掉 GM 往返；这时瓶颈是 launch/并行度，而不是带宽。大矩阵则相反：`A` 和 `X` 的往返是主要访存，必须靠 tiling 和缓存命中来摊薄。

### 7.5 精度策略

- 归一化范数用 fp32 归约；`X` 转成 bf16 做 GEMM，`L0C` 用 fp32 累加。
- `bA + cA^2` 在 fp32 中算，再转回计算 dtype；系数用 fp32 常量。
- Muon 更新步骤的 `W(1−ηλ) − ηsO` 建议在 fp32 中间算，写回参数 dtype；bf16 直接算会掉精度，尤其是 `W` 和 `ηsO` 量级接近时。
- 动量状态建议 fp32；如果显存紧张，至少对 bf16 参数做 fp32 动量，不要用 bf16 动量长期累积。
- 分布式下不同归约顺序会让结果有微小差异；验收用容差，不要求跨卡逐位一致。

### 7.6 形状分档

| 场景 | 典型形状 | 主要瓶颈 | 建议 |
|---|---|---|---|
| 大 dense | 4096×4096、7168×18432 | Cube 算力、Gram 访存 | 分块 GEMM；kernel-per-iteration；SYRK |
| 专家 | 2048×7168、512×7168 | 并行度、launch | 矩阵级并行；一核一矩阵；批量 launch |
| 小 per-head | 128×4096 或更小 | launch、尾块 | 合并矩阵；减少核数；考虑 epilogue 融合 |
| 非矩阵 | embedding、norm、bias | 访存 | 不走 Muon；复用 `ApplyAdamW` |

阈值不要拍脑袋：至少覆盖方阵、2:1、4:1、1:4、短边 128/512/2048 几档，按 `m'`、`n'`、dtype、UB 容量做 autotune。小形状要同时看绝对时延，避免百分比放大噪声。

## 八、分布式语义

![图8 DP、TP 行/列切分、ZeRO/owner-rank 下的正交化语义](assets/fig8_distributed.png)

*图8 DP、TP 行/列切分、ZeRO/owner-rank 下的正交化语义（示意）。列切分用左迭代（`m'×m'` Gram），行切分用右迭代（`n'×n'` Gram）；blockwise 是近似。*

### 8.1 DP

每个 DP rank 持有一份完整参数（或按 ZeRO 切分优化器状态）。梯度先 all-reduce，然后每个 rank 对自己那份完整矩阵做 NS。DP 维不需要为正交化额外通信；如果开了 ZeRO，见 8.3。

### 8.2 TP：行切分与列切分

Muon 的正交化是非线性的全局操作：`O = polar(D)` 依赖 `D` 的所有元素。TP 把矩阵切开后，直接在分片上做 NS 得到的是 `polar(D_i)`，不是 `polar(D)` 的分片。要保持语义，需要让每个 rank 看到全局的 Gram 矩阵和全局范数。

NS 可以写成左迭代或右迭代，两者给出同一个极因子。对 `D = U Σ V^T`：

```text
左迭代：A = D D^T (m×m)，P_L = aI + bA + cA^2，O = P_L D
右迭代：B = D^T D (n×n)，P_R = aI + bB + cB^2，O = D P_R
```

代入 SVD 可以验证两者都等于 `U p(Σ) V^T`；区别是 Gram 矩阵落在短边还是长边。参考实现默认转置后用左迭代；右迭代是等价的分布式写法，本文用 NumPy 对 20×30 随机矩阵验证过，左右差异在 `1e-15` 量级。

这决定了 TP 切分怎么做。下面说的"行/列"是矩阵 `D` 的切分方向，不是 Megatron row/column parallel 的命名；实际映射取决于权重按 `[out,in]` 还是 `[in,out]` 存储。

- **列切分**（每卡全行、部分列，`D = [D_0, ..., D_{P-1}]`，`D_i` 是 `m×n_i`）：`D D^T = Σ_i D_i D_i^T`，所以每卡算本地 `m×m` Gram，all-reduce 得到全局 Gram 和全局范数，再用左迭代 `D_i' = P_L D_i`。本地更新只用自己的列块，精确；每步通信 `m^2`。
- **行切分**（每卡部分行、全列，`D = [D_0; ...; D_{P-1}]`，`D_i` 是 `m_i×n`）：`D^T D = Σ_i D_i^T D_i`，每卡算本地 `n×n` Gram，all-reduce 后用右迭代 `D_i' = D_i P_R`。本地更新只用自己的行块，精确；每步通信 `n^2`。
- 注意：行切分下 `D D^T` 不是 `Σ_i D_i D_i^T`（本地 `D_i D_i^T` 是 `m_i×m_i`，还缺 `D_i D_j^T` 的非对角块）。所以行切分不能直接用左迭代 + 本地 Gram 求和；要么改用右迭代（通信 `n^2`），要么 gather 完整 `D`。

代价：列切分的 Gram all-reduce 是 `m^2`，行切分是 `n^2`。由于 `m' = min`、`n' = max`，列切分（把短边留在行方向）通常更便宜；但分片方向由模型 TP 布局决定，不能随意换。对 `m'=4096`、bf16，`m^2` 单次约 32MB；行切分的 `n^2` 可能大得多。是否比"gather 完整矩阵、算完再 scatter"便宜，取决于 `m'/n'`、TP 大小和互联。

### 8.3 ZeRO/FSDP 与 owner-rank

ZeRO 把优化器状态切到不同 rank 上；一个完整的动量矩阵可能分散在多张卡。两种做法：

- **gather → NS → scatter**：把完整矩阵 gather 到一个 owner，owner 做 NS，再把更新 scatter 回各卡。通信约 `2mn`（gather + scatter），计算集中在一张卡；用"不同矩阵分给不同 owner、按 wave 流水"来均衡负载。公开的 MindSpeed-MM 实现采用这类 owner 方案（按 NS FLOPs 负载均衡选 owner，变长 all-to-all 逐 wave 收发）。
- **分布式 NS**：如 8.2，所有 rank 保留自己的分片，每步 all-reduce Gram；通信 `5m'^2` 或 `5n'^2`（取决于切分方向），计算分散在所有卡。适合 TP 内已经切好、且对应 Gram 边不大的场景。

两者可以组合：TP 维用分布式 NS，DP/ZeRO 维用 owner 或 gather。关键是不要把"参数分片"和"正交化分片"混为一谈：前者是存储布局，后者是算法语义。

### 8.4 EP/MoE 与 per-head

- **EP**：不同专家在不同 rank 上；每个专家矩阵独立正交化，不需要跨专家通信。专家矩阵通常较小，矩阵级并行比"切一个矩阵"更有效。
- **per-head**：如果模型要求按注意力头分别正交化，矩阵形状是 `[num_heads, head_dim, ...]`；TP 切分必须和头对齐，否则要先做 head 重排。QKV 融合权重需要先拆成 Q/K/V，再按头分组。这些是框架层的布局问题；Muon 路径只接收最终的 2D/3D 矩阵。
- **blockwise TP**：把每个 TP 分片独立做 NS，不做 Gram all-reduce。这是近似，语义与全局 NS 不同；可能仍然能训练，但必须用收敛/精度实验验收，不能因为 loss 曲线看起来正常就认为等价。

### 8.5 汇总

| 并行 | 切分对象 | 正交化需要的通信 | 是否精确 |
|---|---|---|---|
| DP | 无（副本） | 梯度 all-reduce（训练本身需要） | 是 |
| TP 行切分 | 行块 | 每步 `n'×n'` Gram all-reduce + 全局范数 | 是（右迭代；归约顺序差异除外） |
| TP 列切分 | 列块 | 每步 `m'×m'` Gram all-reduce + 全局范数 | 是（左迭代；归约顺序差异除外） |
| ZeRO/FSDP | 优化器状态 | gather/scatter 或 owner 转发 | 是（owner 方案） |
| blockwise TP | 分片独立 | 无 | 否，近似 |
| EP | 专家 | 无（专家独立） | 是 |

## 九、代价模型与验收

### 9.1 FLOPs

一次 NS 迭代的乘加数（`m'=min(m,n)`，`n'=max(m,n)`）：

```text
A = X X^T      : m'^2 n'
A^2 = A A      : m'^3
B X            : m'^2 n'
合计           : 2 m'^2 n' + m'^3   MACs
```

5 步：

```text
10 m'^2 n' + 5 m'^3 MACs = 20 m'^2 n' + 10 m'^3 FLOPs
```

方阵 `n×n` 时是 `15n^3 MACs`，即 `30n^3 FLOPs`。几个形状的估算（未计缓存、融合和 launch）：

| 形状（m'×n'） | MACs（5 步） | FLOPs | 访存元素（5 步，保守） | 算术强度（bf16） |
|---|---|---|---|---|
| 4096×4096 | 1.03e12 | 2.06e12 | 8.39e8（1.68 GB） | ≈1229 FLOP/B |
| 7168×18432 | 1.13e13 | 2.26e13 | 3.78e9（7.56 GB） | ≈2993 FLOP/B |
| 2048×7168 | 3.44e11 | 6.87e11 | 3.67e8（0.73 GB） | ≈936 FLOP/B |
| 128×4096 | 6.82e8 | 1.36e9 | 8.44e6（0.017 GB） | ≈81 FLOP/B |

> 访存按每步 `3m'n' + 7m'^2` 元素、5 步、bf16 2 字节估算，未计 L2/UB 命中和融合；算术强度 = FLOPs / 字节。机器平衡点（峰值算力/带宽）因芯片而异，表中只用于判断"计算型/访存型"。

结论：大矩阵是计算型，瓶颈在 Cube 和 Gram 中间矩阵的访存；短边小到 128 以下时，算术强度掉到机器平衡点以下，且 launch/并行度成为更主要的问题。

### 9.2 与训练步的比值

设模型有 `N` 个参数、每步 `D` 个 token，训练前反向约 `6ND` FLOPs。NS 的总量约 `30 Σ n_i^3`（方阵近似）。以 7B、`d=4096`、32 层、每层约 `185 d^3` MACs 的粗估为例：

```text
NS ≈ 2 × 185 × 32 × 4096^3 ≈ 8.1e14 FLOPs
D = 2^22（≈4.19M）时，训练 ≈ 1.76e17 FLOPs，NS 占比 ≈ 0.46%
D = 64K 时，训练 ≈ 2.75e15 FLOPs，NS 占比 ≈ 30%
```

> 这是公式估算，不是实测；实际还要算上 MoE、embedding、TP 切分和融合。它说明一个事实：大 batch 下 NS 的 FLOPs 占比很小，但优化器是串行段，暴露的时延未必小；小 batch/长上下文微调时，NS 可能成为显著开销。

### 9.3 性能验收

- NS 组合：NS 链的时延、有效 TFLOPS、Gram 中间矩阵的访存；与"等价 GEMM 链"对比，区分"矩阵乘本身"和"NS 额外开销"。
- 优化器步：Muon 更新路径的端到端时延、与 AdamW 的步时对比、状态读写的带宽。
- 端到端：训练 step time、NS 暴露时间（是否与反向/通信重叠）、显存占用。
- 分档：至少覆盖 4096 方阵、7168×18432、专家矩阵、128 短边；报告绝对值，不只报告百分比。
- 口径：芯片型号、CANN/编译器版本、dtype、状态 dtype、steps、系数、tiling、是否融合、重复次数和统计量。没有这些，数字不可比。

## 十、正确性、精度与测试矩阵

### 10.1 参考实现

至少准备三层参考：

1. **算法参考（fp64/CPU）**：按同一套归一化、系数、转置和步数实现 NS5，输出 `O_ref`；这是紧容差对拍的对象。
2. **理想极因子（fp64 SVD）**：`U V^T`；用来报告"NS5 离理想正交有多远"，不作为紧容差门槛。
3. **更新参考（PyTorch/NumPy）**：从 `G`、`M`、`W` 出发，逐步实现动量、Nesterov、NS、缩放、weight decay，得到 `W_ref`、`M_ref`；这是 Muon 更新路径的对拍对象。

公开实现里，`torch.optim.Muon`（PyTorch 2.10 起）自带 Keller 约定（EMA 动量、五阶系数、`sqrt(max(1,m/n))` 缩放），可以直接作为第 3 层的交叉验证，避免自己实现时把约定写反。

### 10.2 用例矩阵

| 维度 | 覆盖 |
|---|---|
| 形状 | 方阵、长矩形、宽矩形、`1×n`、`m×1`、奇数尺寸、非对齐尺寸、`m=n=1` |
| dtype | bf16、fp16、fp32；`compute_dtype` 与 `state_dtype` 组合 |
| 数值 | 随机、低秩、秩亏、全零、极小范数、极大范数、NaN/Inf |
| 步数/系数 | 1、3、5、10；Keller、Polar Express、自定义 |
| 转置 | auto / none / force；`m>n`、`m<n`、`m=n` |
| eps | 默认、极大、极小；零矩阵 |
| 更新 | Nesterov 开/关、β=0/0.9/0.95、wd=0/非零、scale 三种模式 |
| 别名 | `out=x`、原地 `param`/`momentum`、workspace 复用 |
| 分布式 | TP=1/2/4/8、DP、ZeRO、EP；全局 NS vs blockwise |
| 批处理 | `[B,m,n]` 逐 batch；3D 专家权重逐专家 vs 展平 |

### 10.3 容差

- **NS5 vs NS5 参考**：bf16 约 `1e-2` 相对误差，fp16 约 `1e-3`，fp32 约 `1e-5`；具体按输出范数和形状调。
- **Muon 更新 vs 更新参考**：在 NS5 参考一致的前提下，误差主要来自动量/缩放的结合顺序和 dtype；bf16 参数写回的容差应覆盖一次舍入。
- **与理想极因子**：报告 `‖O − UV^T‖_F / ‖UV^T‖_F`，NS5 在典型输入上可能是 0.1–0.3 量级（取决于谱），不要用它做紧容差门槛。
- **正交性残差**：`‖O^T O − I‖` 同样只作为质量指标；NS5 不是严格正交。
- **分布式**：全局 NS 的 Gram all-reduce 与单卡结果的差异应只来自归约顺序；blockwise 的结果会显著不同，需要单独验收。

### 10.4 常见错误

1. 用 SVD 极因子做紧容差对拍 NS5，误判"精度不达标"。
2. 忘记归一化，或归一化用了谱范数但系数按 Frobenius 调，导致迭代带偏移。
3. 转置方向搞反，Gram 矩阵变成 `n'×n'`，显存和计算都爆。
4. 动量约定（EMA vs 经典）和参考实现不一致，学习率对不上。
5. 缩放常数（`0.2·sqrt(max)` vs `sqrt(max(1,m/n))`）混用，更新 RMS 差一个量级。
6. 分布式下直接对分片做 NS，却按全局 NS 的曲线判断收敛。
7. bf16 动量长期累积，训练后期出现漂移；或 `W` 更新在 bf16 中做，掉精度。
8. 忽略 `steps=0`、零矩阵、`m=1` 等边界，kernel 除零或越界。

## 十一、小结

- Muon 是矩阵感知的优化器：一份动量 + Newton-Schulz 近似正交化；更新在谱意义上等权，状态比 AdamW 少一份。
- 正交化的是更新量，不是权重；理想极因子保留 `U`、`V`，把奇异值换成 1。
- NS5 是近似：`p^5(σ)` 在 `[0.01,1]` 上大致落在 `[0.68,1.13]`，不要用"严格正交"的容差验收。
- 两个步骤：Newton-Schulz 正交化是无状态计算链，Muon 参数更新是有状态更新壳；第一版用 CANN 已有算子组合实现，融合是后续性能选项。
- Ascend 上：转置让 Gram 落在短边；大矩阵分块 GEMM + 逐迭代同步，小矩阵一核一矩阵；`XX^T` 和 `A^2` 可用 SYRK；归一化/累加用 fp32。
- 分布式：NS 是全局操作；TP 下用 Gram all-reduce 保持精确，ZeRO 下用 owner/gather，blockwise 是近似。
- 缩放、动量、权重衰减的约定必须参数化并在组合路径中写清；当前没有参考实现，正确性先对齐算法，再对齐框架。

## 附录 A 符号表

| 符号 | 含义 |
|---|---|
| `W` | 参数矩阵，`[m,n]` |
| `G` | 梯度，`[m,n]` |
| `M` | 动量缓冲 |
| `D` | 送入 NS 的方向（动量或 Nesterov 组合） |
| `O` | NS 输出，近似 `UV^T` |
| `m, n` | 矩阵行数、列数 |
| `m', n'` | `min(m,n)`、`max(m,n)`；转置后的短边/长边 |
| `σ` | 奇异值 |
| `U, Σ, V` | SVD 的左右奇异向量和对角阵 |
| `β` | 动量系数 |
| `η` | 学习率 |
| `λ` | 权重衰减 |
| `s` | 形状相关缩放 |
| `ε` | 归一化/除零保护 |
| `a, b, c` | NS 五阶系数 |
| `p(σ)` | 单步标量映射 `aσ + bσ^3 + cσ^5` |
| `p^5` | 五步复合映射 |

## 附录 B 与 AdamW 的逐项对照

| 维度 | AdamW | Muon |
|---|---|---|
| 数学形式 | 逐元素 `M/(sqrt(V)+ε)` | 矩阵 `polar(D) ≈ UV^T` |
| 几何 | ℓ∞ / 坐标空间 | 谱范数 |
| 状态 | `M`、`V`（2 份） | `M`（1 份） |
| 主要成本 | 访存 | GEMM 计算 |
| 对形状的依赖 | 无 | 更新 RMS ∝ `1/sqrt(max(m,n))`，需缩放 |
| 对矩阵结构 | 不利用 | 利用奇异值结构 |
| 分布式 | 状态可任意切分 | 正交化全局耦合，需 Gram all-reduce 或 owner |
| 典型超参 | β1=0.9, β2=0.95/0.999 | β=0.95, lr 与 scale 绑定 |
| 适用参数 | 全部 | 2D 隐藏层矩阵；其余 AdamW |

## 附录 C 参考资料

1. Keller Jordan, "Muon: An optimizer for hidden layers in neural networks", 2024. <https://kellerjordan.github.io/posts/muon/>
2. KellerJordan/Muon 参考实现。 <https://github.com/KellerJordan/Muon>
3. Jingyuan Liu et al., "Muon is Scalable for LLM Training", arXiv:2502.16982, 2025.（Moonlight；`0.2·sqrt(max(A,B))` 缩放、weight decay、分布式实现）
4. Kimi Team, "Kimi K2: Open Agentic Intelligence", arXiv:2507.20534, 2025.（MuonClip/QK-clip，1T MoE 规模训练）
5. Noah Amsel, David Persson, Christopher Musco, Robert M. Gower, "The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm", arXiv:2505.16932, 2025.
6. Jeremy Bernstein, Laker Newhouse, "Old Optimizer, New Norm: An Anthology", arXiv:2409.20325, 2024.（谱范数下的最速下降视角）
7. PyTorch 文档，`torch.optim.Muon`（2.10）。 <https://docs.pytorch.org/docs/2.10/generated/torch.optim.Muon.html>
8. MindSpeed-MM 的 Muon/Newton-Schulz 实现（`mindspeed_mm/optimizer/muon/`：`newton_schulz.py`、`kernels.py`、`optimizer.py`、`owner.py`），含 1.5× Gram 变体、FP16 短边 Gram、Polar Express 默认系数与 Ascend 950PR/950DT 的 CATLASS SYRK 路径；master 分支 2026-11-28 核对，具体版本以对应代码为准。
9. CANN 算子原型（`opp/built-in/op_graph/inc/`）：`nn_training_ops.h`、`ops_proto_nn.h`、`elewise_calculation_ops.h`、`ops_proto_math.h`，用于核对 `ApplyMomentum`、`ApplyAdamW`、`MatMul`、`Muls`、`Add`、`ReduceSum` 等算子的输入输出与属性。

> 说明：本文为技术分析，具体实现与性能以对应版本的源码和硬件实测为准。当前任务没有可对照的参考实现，文中性能数字均为待测或公式估算。

## 附录 D 交付状态与待补数据

| 项 | 状态 | 说明 |
|---|---|---|
| NS 组合路径 | 待落地 | 由 `MatMul`/`Muls`/`Add`/`ReduceSum` 等已有算子组合；尚未封装 |
| Muon 更新路径 | 待落地 | 复用 `ApplyMomentum`/`ApplyAdamW` + NS 组合；尚未封装 |
| 参考实现 | 无（本任务） | 公开框架有实现，但不能直接作为本任务组合路径的逐位参考 |
| NS 组合实测 | 待补 | 需 Ascend 目标型号、dtype、steps、tiling、时延/TFLOPS |
| Muon 更新实测 | 待补 | 需端到端步时、状态带宽、与 AdamW 对照 |
| 分布式实测 | 待补 | 需 TP/ZeRO/EP 各档的 Gram all-reduce 与 owner 方案对比 |
| blockwise 精度 | 待定 | 需要收敛/精度实验决定是否可接受 |
