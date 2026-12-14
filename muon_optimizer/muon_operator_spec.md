# MuonUpdate / NewtonSchulz 算子设计说明

## 当前实现（2026-12-14）

[PR #151](https://gitcode.com/cann/ops-tilelang/pull/151) 的 `muon_update(var, update, lr, weight_decay) -> None` 只负责单个本地参数的写回。上层已经完成动量、Nesterov、正交化、缩放与分片。这里先将 `var` 乘以 `1 - lr * weight_decay`，再减去 `lr * update`。只修改 `var`，BF16 保留衰减后的中间舍入。两个张量均为连续 ND 格式，支持同形同 dtype 的 1～8 维 FP32 或 BF16 数据。

| 输入 | CANN foreach 两步合计 µs | TileLang 融合 µs | 加速比 | 时延缩短 |
| --- | ---: | ---: | ---: | ---: |
| FP32 128×4096 | 11.8280 | 3.5125 | 3.37× | 70.30% |
| FP32 4096×4096 | 92.9675 | 68.9805 | 1.35× | 25.80% |
| BF16 4096×4096 | 47.6465 | 35.8230 | 1.33× | 24.82% |
| BF16 8×2048×2048 | 94.7975 | 69.6250 | 1.36× | 26.55% |

各组使用 msprof 的 20 轮设备时延中位数。CANN 对照为单张量 ForeachMulScalar 与 ForeachAddList 两次调用。详见[时延、流水与复现方法](muon_update_performance.md)。

## 历史草案 v0.1（2026-11-30）

> 以下第 0～8 节和附录记录早期完整优化器方案。原型的 `grad`、`accum`、NS 迭代以及多次派发都不属于 #151 的写回接口。历史时延与本页上表覆盖不同的计算范围。
> 配套 golden：`golden_muon.py`（fp64 / CPU / PyTorch，自检全部通过）
> 关联分析：`muon简述及算子分析.md` 第三、五、六、七、十章

## 0 交付清单

| 条目 | 内容 | 状态 |
|---|---|---|
| `golden_muon.py` | `resolve_schedule` / `newton_schulz` / `update_scale` / `muon_update` 及自检 | 完成，可直接对拍 |
| 本文 §3 | `NewtonSchulz` 算子信息、参数接口 | 草案，待评审 |
| 本文 §4 | `MuonUpdate` 算子信息、参数接口 | 草案，待评审 |
| `newton_schulz` kernel | TileLang（Ascend）v1：`tilelang/examples/ascend/newton_schulz/kernel.py` | 完成，34 个用例对拍通过 |
| `muon_update` kernel | 同目录 `muon_update.py`，复用 NS 迭代 | 完成，25 个用例对拍通过 |
| 图模式适配 | torch_npu 注册、aclnn 接口 | 待开发 |

两个算子的定位：

- `NewtonSchulz`：把任意矩阵映射到近正交矩阵，输入输出同形，无状态。可单独发版、单独验证。
- `MuonUpdate`：无状态的单步优化器更新（输入旧 `var`/`accum`/`grad`，输出新值）。内部完成动量 → Nesterov → NS → 缩放 → weight decay。它是 Muon 的**主路径**，`NewtonSchulz` 是它的子过程，也可被分布式/分块实验单独调用。

## 1 符号与约定

| 符号 | 含义 |
|---|---|
| `G` | 梯度，`[m,n]` 或 `[B,m,n]` |
| `W` / `var` | 参数 |
| `M` / `accum` | 动量缓冲（与 `W` 同形） |
| `β` | `momentum`，默认 0.95 |
| `η` | 学习率 `lr`，每步可变，作为**输入** |
| `λ` | 解耦 weight decay，默认 0.1 |
| `s` | 形状相关缩放因子 |
| `D` | 送入正交化的方向 |
| `O` | 正交化结果（近极因子） |
| `m', n'` | `min(m,n)`, `max(m,n)` |
| `‖·‖_F` | Frobenius 范数 |

**动量约定**：本设计采用 EMA 写法（Keller Jordan / `torch.optim.Muon` / MindSpeed-MM 一致）：

```text
M_t = β·M_{t-1} + (1−β)·G_t
D_t = β·M_t + (1−β)·G_t     (nesterov=True)
D_t = M_t                   (nesterov=False)
```

经典动量写法（Moonlight / Kimi K2：`M ← βM + G`，`D = G + βM`）与 EMA 写法只差一个**正的常数因子** `(1−β)`：`M_EMA = (1−β)·M_classic`、`D_EMA = (1−β)·D_classic`。由于 NS 先按 Frobenius 范数归一化，正因子在输出 `O` 上被约掉，**两套约定的最终参数更新相同**；差别只体现在动量缓冲的存储值（影响 checkpoint 兼容，比值 `1/(1−β)`）以及归一化中 `eps` 的相对大小（`eps=1e-7` 时可忽略）。不要在同一套参数里混用两套写法，否则状态对不上。

**dtype**：golden 全程 fp64；算子内部 fp32 计算、按张量 dtype 回写（见 §3.6、§4.6）。

**形状**：支持 2-D 单矩阵和 3-D 批处理 `[B,m,n]`；3-D 语义是逐矩阵独立归一化、独立迭代，缩放因子按单矩阵 `(m,n)` 计算。

## 2 数据流与职责边界

```text
          G_t            M_{t-1}          W_{t-1}           lr_t
           │                │                │                │
           ├── (1) M_t = βM_{t-1} + (1−β)G_t                    │   元素级
           ├── (2) D_t = βM_t + (1−β)G_t   (nesterov)            │   元素级
           ├── (3) O_t = NS(D_t)                                  │   NewtonSchulz
           ├── (4) s = scale(m,n)                                 │   标量
           └── (5) W_t = W_{t-1}(1−ηλ) − η·s·O_t  ───────────────┘   元素级
```

- `NewtonSchulz` 只负责 (3)：输入 `D`，输出 `O`，与优化器状态无关。
- `MuonUpdate` 负责 (1)(2)(3)(4)(5) 的全部，是框架在训练循环里调用的单算子。
- 若框架选择"NS 单独一个算子 + 其余用现有 elementwise 算子组合"（分析文档 §6.2 的方案 a），则只需 `NewtonSchulz`，剩余步骤用 `Muls`/`Add`/`Axpy` 表达；此时 `M` 的更新顺序必须正确（`D` 用更新后的 `M`）。

## 3 NewtonSchulz 算子

### 3.1 功能

对每个 `m×n` 矩阵做归一化 Newton-Schulz 迭代，输出近似极因子 `O ≈ UV^T`（`D = UΣV^T`）。用于 Muon 的正交化步骤，不依赖优化器状态。

### 3.2 数学定义

```text
X  = 输入矩阵（若 m > n 且 transpose=auto，先转置成 m'×n'）
X0 = X / (‖X‖_F + eps)                      # 范数 fp32 归约
for k = 0 .. steps-1:
    A  = X·X^T                              # m'×m'
    X  = a_k·X + (b_k·A + c_k·A²)·X         # 等价于 X ← (a_k I + b_k A + c_k A²)X
Y  = X（若前面转置过，转回原方向）
```

其中 `(a_k,b_k,c_k)` 由 `coefficients` 给出；列表按 3 个一组，步数超过组数时**重复最后一组**（Keller 系数长度为 3，即每一步都用同一组）。

性质：

- `steps=0` 时退化为"仅归一化"，输出 `X0`（调试/精度用途）。
- 秩亏输入输出为部分等距矩阵，数值有定义；零矩阵输出全 0（`eps > 0` 时）。
- 单向量矩阵（`1×n` / `m×1`，秩 1）在 5 步 Keller 系数下收敛到非 1 的固定点附近，与理想极因子相对误差约 30%——这是算法特性（`p(1)=0.701`），不是实现错误。验收时对这类形状要么放宽，要么改用 You / Polar Express 系数（实测 5 步误差约 2%）。

### 3.3 算子原型（REG_OP）

```cpp
REG_OP(NewtonSchulz)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .ATTR(steps, Int, 5)
    .ATTR(eps, Float, 1e-7)
    .ATTR(coefficients, ListFloat, {3.4445, -4.7750, 2.0315})
    .ATTR(transpose, Int, 0)
    .ATTR(dst_type, Int, 0)
    .OP_END_FACTORY_REG(NewtonSchulz)
```

### 3.4 参数接口

**输入**

| 名称 | dtype | 形状 | 说明 |
|---|---|---|---|
| `x` | fp16 / bf16 / fp32 | `[m,n]` 或 `[B,m,n]` | `m,n ≥ 1`，`B ≥ 0`；要求连续内存 |

**输出**

| 名称 | dtype | 形状 | 说明 |
|---|---|---|---|
| `y` | 同 `x`，或 fp32（`dst_type=1`） | 同 `x` | 数值与输入不别名 |

**属性**

| 名称 | 类型 | 默认 | 取值 | 说明 |
|---|---|---|---|---|
| `steps` | int | 5 | `[0, 100)` | 迭代步数；0 = 只归一化 |
| `eps` | float | `1e-7` | `≥ 0` | 归一化分母保护：`X/(‖X‖_F+eps)` |
| `coefficients` | list\<float\> | Keller：`[3.4445, -4.7750, 2.0315]` | 非空、长度为 3 的倍数 | 按 3 个一组；不足步数时重复最后一组；要求有限值。预设名（`keller`/`you`/`polar_express`）由框架在 host 侧展开成数值列表后再传 attr |
| `transpose` | int | 0 | 0/1/2 | 0=自动（`m>n` 时转置）；1=不转置；2=强制转置 |
| `dst_type` | int | 0 | 0/1 | 0=与 `x` 同 dtype；1=输出 fp32 |

**Python 接口（建议）**

```python
torch.ops.npu.npu_newton_schulz(
    x,
    steps: int = 5,
    eps: float = 1e-7,
    coefficients: Optional[List[float]] = None,   # None -> Keller
    transpose: int = 0,
    dst_type: int = 0,
) -> Tensor
```

**aclnn 接口（建议签名，以最终注册为准）**

```c
aclnnStatus aclnnNewtonSchulzGetWorkspaceSize(
    const aclTensor *x, aclTensor *y,
    int64_t steps, double eps, const aclFloatArray *coefficients,
    int64_t transpose, int64_t dstType,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnNewtonSchulz(
    void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);
```

### 3.5 形状与 dtype 约束

- 维度必须是 2 或 3；3-D 时第一维是批，逐矩阵独立处理。
- `m ≥ 1`、`n ≥ 1`；`B = 0` 时直接返回空输出。
- 所有 dtype 组合中，**归一化范数用 fp32 归约**（输入 bf16/fp16 先按 fp32 统计），否则大矩阵方差累积误差明显。
- 不支持 `m=0` 或 `n=0`（无定义），host 侧应返回参数校验错误（ACLNN / ACL 参数错误码）。
- `eps` 极大（如 1e10）时输出接近 0；`eps=0` 且输入全零时产生 NaN——语义上不做特殊截断。

### 3.6 精度策略

| 环节 | 精度 |
|---|---|
| 归一化范数 | fp32 累加（Sum of squares），开方 fp32 |
| 归一化后的 `X` | 按 `compute dtype` 存：v1 建议 fp32；后续快路径 bf16（标准 NS）/ fp16（Gram 变体） |
| GEMM `A = XXᵀ`、`A²`、`(bA+cA²)X` | 输入 compute dtype，**L0C fp32 累加** |
| 多项式组合 `bA + cA²` | fp32 常量、fp32 elementwise，再转 compute dtype |
| 输出 | 按 `dst_type` 回写；fp32 中间结果不要中途截断到 bf16 |

参考数值：bf16 计算相对 fp64 golden 约 `4e-3 ~ 1e-2`；fp16 约 `1e-3` 量级；fp32 约 `1e-5`。与**理想 SVD 极因子**的差在典型随机矩阵上 0.1~0.3（§10.3），不能作为紧容差门槛。

### 3.7 边界行为

| 场景 | 行为 |
|---|---|
| 全零矩阵 | `X0 = 0`，输出全 0（`eps>0`） |
| 极小范数（如 `1e-30`） | `X0` 仍为单位范数方向；归一化起保护作用 |
| 极大范数 | 平方和可能超出 fp32 范围（阈值随元素数变化，RMS 约 `1e16` 量级起就要注意）；训练分布内不会出现，host 侧可加检查/告警 |
| 低秩 / 秩亏 | 输出为部分等距矩阵，有限值，不报错 |
| NaN / Inf 输入 | 原样传播（不做 clamp），与 PyTorch 语义一致 |
| `steps=0` | 输出 `X/(‖X‖_F+eps)`（转置回来后的方向） |
| `transpose=1` 且 `m>n` | 数学仍正确，但 Gram 变成 `m×m`，计算量更大；仅用于对拍 |
| 3-D 批 | 逐矩阵独立归一化；批内形状必须一致 |

### 3.8 性能要点

- 每步 3 个 GEMM：`m'×n'×m'`（Gram）、`m'×m'×m'`（`A²`）、`m'×m'×n'`（`(bA+cA²)X`）；FLOPs/步 = `4·m'²·n' + 2·m'³`。
- 5 步即 15 个 GEMM，是 Muon 的主要算力开销；形状分档见分析文档 §7.6。
- 常驻 workspace：`X` 两份（`m'×n'`，ping-pong）、`A`/`A²`（`m'×m'`）、归一化临时量。
- 可选优化（不改变语义）：长边超过短边 1.5× 且 5/10 步时用 Gram 变体（MindSpeed-MM 的 reset 分段 `[0,2)[2,5)` / `[0,2)[2,5)[5,7)[7,10)`），把与长边的乘积降到每段一次；950 系列可用 CATLASS SYRK 只算三角。

### 3.9 golden

```python
from golden_muon import newton_schulz
y = newton_schulz(x, steps=5, eps=1e-7, coefficients=None,
                  transpose=0, dst_type=0)
```

参数一一对应；golden 用 fp64 计算，`transpose=0` 的自动规则与算子定义一致（`m>n` 时转置）。

## 4 MuonUpdate 算子

### 4.1 功能

Muon 优化器的单步参数更新：动量 EMA → Nesterov 方向 → Newton-Schulz 正交化 → 形状缩放 → 解耦 weight decay。无状态（状态由调用方以 `accum`/`var` 张量传入），每步可调用一次，供训练主路径使用。

### 4.2 数学定义

```text
M' = β·M + (1−β)·G
D  = β·M' + (1−β)·G     (use_nesterov=True)
D  = M'                 (use_nesterov=False)
O  = NS(D; ns_steps, ns_eps, ns_coefficients)
s  = scale(m,n)
W' = W·(1 − η·λ) − η·s·O
```

`scale(m,n)`：

| `scale_mode` | 公式 | 对应实现 |
|---|---|---|
| 0 | `1` | 关闭缩放，由调用方处理（如 blockwise 实验） |
| 1 | `scale_const·sqrt(max(m,n))` | Moonlight / MindSpeed-MM（`scale_const=0.2`，`match_rms_adamw`） |
| 2 | `sqrt(max(1, m/n))` | Keller Jordan / `torch.optim.Muon`（`adjust_lr_fn="original"`） |

注意三点：

- weight decay 用的是**原始 `η`**，不是 `η·s`；这是 Muon 的实现共识，写反会让衰减随形状漂移。
- `s` 是标量（3-D 时批内各矩阵同形，共用一个 `s`）。
- `(m,n)` 默认取输入张量形状；当参数/动量被切分（ZeRO、owner、行切分）时，实际传入的是分片形状，必须用 `scale_m`/`scale_n` 指定**全局参数形状**，否则 `s` 会随切分方式变化。MindSpeed-MM 的 `adjust_lr_wd_for_muon` 用的也是全局 `param_shape`。

### 4.3 算子原型（REG_OP）

```cpp
REG_OP(MuonUpdate)
    .INPUT(var, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(accum, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(grad, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(lr, TensorType({DT_FLOAT}))
    .OUTPUT(var, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(accum, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .ATTR(momentum, Float, 0.95)
    .ATTR(use_nesterov, Bool, true)
    .ATTR(weight_decay, Float, 0.1)
    .ATTR(scale_mode, Int, 1)
    .ATTR(scale_const, Float, 0.2)
    .ATTR(scale_m, Int, 0)
    .ATTR(scale_n, Int, 0)
    .ATTR(ns_steps, Int, 5)
    .ATTR(ns_eps, Float, 1e-7)
    .ATTR(ns_coefficients, ListFloat, {3.4445, -4.7750, 2.0315})
    .OP_END_FACTORY_REG(MuonUpdate)
```

`var`/`accum` 的输出与输入同址（in-place），与 `ApplyMomentum` 的约定一致；图模式下若需要 out-of-place，由框架插入拷贝或使用 `out` 变体。

### 4.4 参数接口

**输入**

| 名称 | dtype | 形状 | 说明 |
|---|---|---|---|
| `var` | fp16 / bf16 / fp32 | `[m,n]` 或 `[B,m,n]` | 参数；与 `grad`、`accum` 同形同 dtype |
| `accum` | 与 `var` 同 dtype，推荐 fp32 | 同 `var` | 动量缓冲；fp32 存储可避免长期累积掉精度 |
| `grad` | 同 `var` | 同 `var` | 本步梯度 |
| `lr` | fp32 | 标量（0-d 或 `[1]`） | 当前学习率；host 侧统一转 fp32 |

**输出**

| 名称 | dtype | 形状 | 说明 |
|---|---|---|---|
| `var` | 同输入 `var` | 同 `var` | 更新后参数（in-place） |
| `accum` | 同输入 `accum` | 同 `accum` | 更新后动量（in-place） |

**属性**

| 名称 | 类型 | 默认 | 取值 | 说明 |
|---|---|---|---|---|
| `momentum` | float | 0.95 | `[0, 1)` | 动量系数 β |
| `use_nesterov` | bool | true | — | 是否用 Nesterov 方向 |
| `weight_decay` | float | 0.1 | `≥ 0` | 解耦衰减系数 λ |
| `scale_mode` | int | 1 | 0/1/2 | 见 §4.2 表 |
| `scale_const` | float | 0.2 | `> 0` | 仅 `scale_mode=1` 使用 |
| `scale_m` | int | 0 | `≥ 0` | 缩放用的全局行数；0 = 取输入 shape |
| `scale_n` | int | 0 | `≥ 0` | 缩放用的全局列数；0 = 取输入 shape |
| `ns_steps` | int | 5 | `[0, 100)` | 透传 `NewtonSchulz` |
| `ns_eps` | float | `1e-7` | `≥ 0` | 透传 |
| `ns_coefficients` | list\<float\> | Keller | 长度 3 的倍数 | 透传；语义同 §3.4 |

**Python 接口（建议）**

```python
var, accum = torch.ops.npu.npu_muon_update(
    grad, var, accum, lr,
    momentum=0.95,
    nesterov=True,
    weight_decay=0.1,
    scale_mode=1,
    scale_const=0.2,
    scale_m=0,          # 0 = 用输入 shape；分片状态传全局行数
    scale_n=0,          # 0 = 用输入 shape；分片状态传全局列数
    ns_steps=5,
    ns_eps=1e-7,
    ns_coefficients=None,   # None -> Keller
)
```

返回原地更新后的 `var`、`accum` 句柄，便于链式调用；数值等价于 golden 返回的新张量。

**torch_npu 参数映射（对拍用）**

| `torch.optim.Muon` | 本算子 |
|---|---|
| `lr` | `lr` 输入 `η` |
| `momentum` | `momentum` |
| `nesterov` | `use_nesterov` |
| `weight_decay` | `weight_decay` |
| `eps` | `ns_eps` |
| `ns_steps` | `ns_steps` |
| `adjust_lr_fn="original"`（默认） | `scale_mode=2` |
| `adjust_lr_fn="match_rms_adamw"` | `scale_mode=1, scale_const=0.2` |

**MindSpeed-MM 参数映射**

| MindSpeed-MM 行为 | 本算子设置 |
|---|---|
| EMA 动量（`lerp_`） | 默认约定，无需切换 |
| 默认系数 Polar Express | `ns_coefficients` 传 §附录 A 的 damped 数值（本算子默认 Keller，**不传就会不一致**） |
| `0.2·sqrt(max(m,n))` 缩放 | `scale_mode=1, scale_const=0.2` |
| weight decay 用原始 lr | 默认行为一致 |
| Gram NS（fp16、5/10 步、长边 >1.5×短边） | v1 不暴露；属实现级优化，数学等价（精确算术下），数值上因 reset 分段会有差异，验收需单独容忍 |

### 4.5 形状与 dtype 约束

- `grad`、`var`、`accum` 必须同形同 dtype（`accum` 例外策略见下）；维度 2 或 3。
- `accum` 允许与 `var` 不同 dtype 作为**后续扩展**（fp32 状态 + bf16 参数）；v1 先要求同 dtype，避免 kernel 分支过多。因此 v1 里 `accum` 想用 fp32，`var` 也应为 fp32；bf16 参数配 fp32 动量放到 v1.1。
- `lr` 必须是 fp32 标量；bf16 学习率没有意义，host 侧先 cast。
- `var`/`accum` 与 `grad` 不得别名（`grad` 只读）。
- `m,n ≥ 1`；`B = 0` 时无操作，直接返回。
- 属性在 host 侧校验：`momentum ∈ [0,1)`、`weight_decay ≥ 0`、`scale_const > 0`、`scale_m`/`scale_n` 同时为 0 或同时 >0（单边为 0 报错）、`ns_steps ∈ [0,100)`、`ns_coefficients` 非空且长度为 3 的倍数、`eps ≥ 0`。

### 4.6 精度策略

与分析文档 §7.5 一致：

| 环节 | 精度 |
|---|---|
| 动量 `βM+(1−β)G` | fp32 计算；写回 `accum` dtype（推荐 fp32） |
| Nesterov 组合 | fp32；`D` 以 compute dtype 进入 NS |
| NS 内部 | 同 §3.6（fp32 归约、fp32 累加、系数 fp32） |
| `W(1−ηλ) − ηsO` | fp32 中间量，最后一次舍入写回 `var` dtype；bf16 直接算在 `W` 与 `ηsO` 量级接近时会掉精度 |
| `s`、`ηλ`、`ηs` | host 或 tiling 初始化时用 fp32 算好，逐元素路径只读标量；不要用 bf16 标量 |

不要求跨卡逐位一致；不同归约顺序导致的差异用容差吸收。

### 4.7 边界行为

| 场景 | 行为 |
|---|---|
| `η=0` | `W` 不变；`M` 仍会更新（优化器状态语义） |
| `λ=0` | 无衰减项 |
| `β=0` | `M'=G`；`D=G`（Nesterov 退化） |
| 0 步 NS | `O = D/(‖D‖_F+eps)`，更新仍为 `−ηsO` |
| `grad` 全零 | `M'` 收缩；`O` 若 `D` 为 0 则全 0，`W` 只受衰减 |
| NaN / Inf | 传播到 `M`/`W`，不 clamp |
| 3-D | 逐矩阵更新；`lr`、`s`、`λ` 对所有矩阵相同 |
| 参数非连续 | v1 要求 host 侧 `contiguous()` |

### 4.8 性能要点

- 算术主体是 NS 的 15 个 GEMM（5 步）；元素级部分只有 `O(mn)`，相对可忽略。
- 融合收益：省掉 `D`/`O` 的一次 GM 写 + 一次 GM 读（各 `m·n` 个元素）；`O` 不落 GM 时，额外 workspace 约为 `m'·n'·2 ~ 3` 份 fp32。
- 大矩阵以 GEMM 为主，融合只影响带宽尾项；小矩阵（per-head、`m'` 小）launch 与尾块才是瓶颈，融合收益更明显。
- `s`、`ηλ`、`ηs` 在 host/tiling 初始化时算一次即可，逐元素循环只读标量；不要在 kernel 里按元素重算 `sqrt` 或幂。

## 5 组合形态与实现建议

分析文档 §6 给了三种落地方式，对应到本设计：

| 形态 | 组成 | 适用 |
|---|---|---|
| A. 纯图组合 | 现有 `ApplyMomentum`（或 `Muls`/`Add`）+ `NewtonSchulz` + `Axpy` | 快速跑通、先验证 NS 正确性；`O` 需落 GM |
| B. 融合 `MuonUpdate` | 单算子完成 5 个步骤 | 训练主路径；省 GM 往返、省一次调度 |
| C. 混合 | `MuonUpdate` 内部调用 `NewtonSchulz` 的 kernel/实现 | kernel 开发复用，接口对外仍是 B |

建议顺序：先用 A 把 `NewtonSchulz` 对拍通过（它以 `golden_muon.newton_schulz` 为唯一标准），再实现 B 并复用同一套 NS tiling；A 与 B 的差异应只来自 `O` 的中间 dtype 和舍入。

> 陷阱：`ApplyMomentum` 用经典动量写法（`accum ← β·accum + grad`，`var -= lr·accum`）。它的动量方向与 EMA 约定差 `(1−β)`，但 NS 的归一化会约掉这个正因子，所以送进 `NewtonSchulz` 的方向可以直接用经典方向（如果要严格对齐 golden，仍建议显式写 EMA）。真正不能做的是直接用 `ApplyMomentum` 的 `var -= lr·accum` 写回——Muon 的写回必须是 `W ← W(1−ηλ) − ηsO`。若把 `accum` 作为长期状态保存，注意两种约定下缓冲值相差 `1/(1−β)`。

## 6 分布式语义与 v1 边界

- **DP / ZeRO**：`MuonUpdate` 逐卡独立调用，无跨卡通信；ZeRO/owner 方案下调用方先把同形矩阵堆成 `[B,m,n]`，一次调用处理一批，正好用上 3-D 支持。若 owner 只持有行分片，用 `scale_m`/`scale_n` 传全局形状，保证缩放与不切分时一致。
- **TP 列切分**（每卡持有完整行、部分列）：Gram `X_i X_iᵀ` 需跨卡求和，本算子 v1 **不做内部通信**。两条路：
  1. 调用方 all-gather 成完整矩阵再调用（简单，多一次通信/内存）；
  2. 按 MindSpeed-MM 的 Gram 分布式路径：`ns_steps∈{5,10}`、行是短边且长边 >1.5×短边时，对 fp32 部分 Gram 做 all-reduce——这需要 kernel 支持 partial-Gram 输入，建议作为 v2 扩展，不在 v1 暴露。
- **EP / MoE 3-D**：逐专家正交化即 3-D 语义；若模型要求"专家维展平成一个 2D 矩阵"，调用方自行 reshape，算子不猜测。
- **跨卡一致性**：不承诺逐位一致；同系数、同步数下相对误差应在容差内。

## 7 测试矩阵与验收

### 7.1 功能用例

| 维度 | 取值 |
|---|---|
| 形状 | `1×1`、`1×n`、`m×1`、方阵 `32/128/256/1024`、`128×512`、`512×128`、`7168×18432`（host 级）、3-D `[8,128,256]`、`[64,64,64]` |
| dtype | NS：fp32 / fp16 / bf16，`dst_type=1`；MuonUpdate：`var`/`grad` 三种 dtype × `accum` 同 dtype |
| 步数/系数 | `steps=0/1/3/5/10`；Keller、You、Polar Express、自定义长度 6 的 schedule |
| 转置 | `transpose=0/1/2`；`m>n`、`m<n`、`m=n` |
| 优化器 | `nesterov` 开/关；`β=0/0.9/0.95`；`λ=0/0.1`；`η=0/1e-3/0.02` |
| 缩放 | `scale_mode=0/1/2`；`scale_const=0.2/1.0`；`scale_m/scale_n` 覆盖（分片全局形状） |
| 数值 | 随机、低秩、秩亏、全零、极小范数、NaN/Inf |
| 批处理 | `B=0`、`B=1`、`B=8`；batch 内与逐矩阵循环一致 |
| 别名 | `var`/`accum` 原地；`grad` 只读 |

### 7.2 容差（相对 Frobenius 误差，对 golden fp64）

| 路径 | fp32 | fp16 | bf16 |
|---|---|---|---|
| `NewtonSchulz` 输出 | `≤ 1e-5` | `≤ 5e-3` | `≤ 2e-2` |
| `MuonUpdate.accum` | `≤ 1e-6` | `≤ 2e-3` | `≤ 1e-2`（bf16 状态） |
| `MuonUpdate.var` | `≤ 1e-5` | `≤ 5e-3` | `≤ 2e-2` |

与 `torch.optim.Muon`（2.10，内部 bf16 NS）交叉验证时用 `≤ 3e-2`，并对 `adjust_lr_fn` 做映射（§4.4）；这是实现级验证，不是主门槛。

### 7.3 自检现状

`python3 -I golden_muon.py` 当前通过：

```text
[PASS] NS5 vs polar（256²、128×512、20×30、1×64、64×1；rel_err 0.205~0.304）
[PASS] 预设排序 you(0.017) < polar_express(0.085) < keller(0.213)
[PASS] momentum buffer vs torch.optim.Muon（rel_err 0）
[PASS] param vs torch（bf16 NS 容差内）
[PASS] batched == per-matrix loop
[PASS] scaled update RMS ≈ 0.2（实测 0.181）
[PASS] zero matrix / steps=0 / NaN propagates
[PASS] schedule：单组复用、短 schedule 重复最后一组
[PASS] scale_shape 覆盖：分片按全局形状缩放
```

### 7.4 历史实现与测量（完整优化器，含 NS）

代码在 `tilelang` 仓库 `examples/ascend/newton_schulz/`（分支
`feat/muon-newton-schulz`）：`kernel.py`（NewtonSchulz）、`muon_update.py`
（MuonUpdate，自动选择单核/多块）、`multiblock.py`（多块路径）、三个测试文件
（34 + 25 + 53 个用例）和三个 benchmark。

实现形态：

- **v1（单核）**：归一化与动量/方向计算按列分块（两遍：先求平方和或写未归一化方向，再缩放），UB 占用与长边无关；Gram `XXᵀ`、`A²`、`(bA+cA²)X` 全部走 Cube GEMM，FP32 累加；`Xᵀ` 由 GM→L1 转置加载得到。
- **多块**（`m*m*n*steps ≥ 1.6e7` 自动启用，或 `mb=True`）：一步 11 次派发 —— `muon_prep_rows`（32 块行切）+ 5×（`ns_gram_rows` 4×4 tile / `ns_step` 16 块列切）；归一化折进首步系数，解耦权重衰减折进末步 epilogue。iterate 用 **fp16**（fp32 输入仍保持 fp32 iterate）；16-bit GEMM 操作数把 128×4096 的 Gram / 输出从 17.1 / 21.8 µs 降到 6.9 / 6.9 µs。
- 驱动直调 `adapter.executable`（跳过 JIT 封装，逐位一致），host 派发 ~6.5 µs/次；整步可被 `torch.npu.NPUGraph` 捕获（需先安装 torch 流交换），replay 43–85 µs。

实测（5 步、bf16 输入、`scale_mode=2`，同进程 3×50 排队取最优）：

| 形状 | v1 单核 | 多块 eager | 多块 NPU Graph |
|---|---|---|---|
| 128×256 | 181.3 µs | 92.3 µs | 43.3 µs |
| 128×512 | 305.7 µs | 91.3 µs | 46.8 µs |
| 128×1024 | 556.8 µs | 92.7 µs | 45.9 µs |
| 128×2048 | 1057.5 µs | 91.1 µs | 58.4 µs |
| 128×4096 | 2060.1 µs | 92.0 µs | 85.0 µs |

分阶段（128×4096）：v1 为 prep 287.1 / iterate 1683.4 / apply 88.6 / total 2058.0 µs；
多块设备时间（msprof）为 prep 6.5 / Gram 6.9 / 单个 NS step 6.9 µs，合计 73.5 µs。

带宽与算力利用率（128×4096，设备 73.5 µs；名义流量按每次 GM 读写累加，不扣 L2）：

| 项 | 数值 |
|---|---|
| 每元素流量 | 132 B（prep 8 + 5×(Gram 16 + step 8) + apply 4） |
| 总流量 | ~69 MB |
| 有效带宽 | 941 GB/s = 4 TB/s 的 23.5% = 16 块拷贝上限（1776 GB/s）的 53% |
| 有效算力 | 18.5 TFLOPS = 实测 16 块 16-bit GEMM 上限（19.6 TFLOPS）的 94% |

多块路径已把 16 块的 Cube 吃满，剩余成本是 host 派发（11 次 launch），由 NPU 图
消掉；该算子是**算力/派发受限**，带宽利用率不是它的决策指标。

精度（把同样舍入后的输入喂给 fp64 golden；64×64 / 128×256 / 128×512 / 128×1024，3 个种子取最差）：

| dtype | `var` | `accum` |
|---|---|---|
| bf16 | 6.0e-5 | 4.1e-4 |
| fp16 | 6.9e-6 | 5.6e-5 |
| fp32 | 5.1e-8 | 4.1e-8 |

多块 fp16 iterate 整步对 fp64 golden：`var` 5.0e-5、`accum` 4e-8；5 步后 fp16
比 bf16 准 8 倍（4.9e-4 vs 3.9e-3），CANN 组合路径为 bf16、图内 110 µs。

边界与已知瓶颈：

- 单核路径短边（`min(m,n)`）要求 32 的倍数且 ≤ 128：Gram 与 `A²` 常驻 L1、整个 NS 状态在 1 个 AI core 上。
- 多块路径额外要求形状可分块（`m%2==0`、`m/nb ≥ 16`、`n/nb` 是 32 的倍数）；`mb=True/False` 可强制。128×128、64×512 多块反而慢，留在 v1。
- 仅 2-D；3-D 批处理在 Python 层循环。

## 8 待定项

| 项 | 现状 | 建议 |
|---|---|---|
| `momentum`/`weight_decay` 是否改为输入 | 现为属性（图模式编译期常量） | 若需要 momentum warmup / 动态 wd，改为标量输入；`lr` 已是输入 |
| `accum` 是否允许 fp32 状态 + bf16 参数 | v1 要求同 dtype | 大模型训练价值高，建议 v1.1 支持；kernel 按两条分支实现 |
| Gram NS / SYRK 路径 | 未暴露 | 作为 `NewtonSchulz` 内部优化，语义不变；验收需与标准 NS 分开定容差 |
| TP 列切分 partial-Gram | v1 不支持 | v2 增加可选输入/属性，由调用方负责 all-reduce |
| `steps` 上限 100 | 暂定 | 实际上 5/10 足够；上限只用于防御非法属性 |
| 输出 `dst_type` 之外的 out 参数 | 无 | 如需与现有图模式对齐，再评估 |
| 确定性 | 未承诺跨卡逐位一致 | 用容差验收；同卡同输入应可复现 |

## 附录 A 系数预设

Keller（默认，每步同一组）：

```text
(3.4445, -4.7750, 2.0315)
```

You（5 步）：

```text
(4.0848, -6.8946, 2.9270)
(3.9505, -6.3029, 2.6377)
(3.7418, -5.5913, 2.3037)
(2.8769, -3.1427, 1.2046)
(2.8366, -3.0525, 1.2012)
```

Polar Express（5 步，已按 1.05 安全因子阻尼，数值取自 MindSpeed-MM `api_coefficients.py`）：

```text
(7.892583, -20.383014, 13.555306)
(3.911485, -2.546464, 0.426899)
(3.760658, -2.512819, 0.432365)
(3.160400, -2.149650, 0.399637)
(2.191097, -1.441662, 0.328146)
```

注意：本算子默认 Keller；MindSpeed-MM 默认 Polar Express。对拍前先对齐系数，否则两个输出之间的相对差约 15%~20%（随机矩阵实测），看起来像实现错误。

参考误差（fp64，128×256 高斯随机矩阵，与理想极因子的相对 Frobenius 误差）：You 5 步约 `1.7%`，Polar Express 5 步约 `8.5%`，Keller 5 步约 `21%`。这个排序与形状/谱分布有关，只用来解释"为什么换系数会对不上"，不能当作验收门槛；验收一律以**同系数**的 fp64 golden 为准。

表中数值保留 6 位小数；正式验收请直接用 `golden_muon` 里的 `POLAR_EXPRESS_COEFFICIENTS` / `YOU_COEFFICIENTS` 常量（完整精度）。

## 附录 B golden 使用说明

```python
import sys, torch
sys.path.insert(0, "/path/to/muon_optimizer")
from golden_muon import newton_schulz, muon_update, update_scale, resolve_schedule

# NewtonSchulz（coefficients 可用预设名，golden 会展开成数值三元组）
o_ref = newton_schulz(d.cpu(), steps=5, eps=1e-7, coefficients="you",
                      transpose=0, dst_type=0)

# 单步更新
w_ref, m_ref, o_ref = muon_update(
    g.cpu(), w.cpu(), m.cpu(), lr=0.02,
    momentum=0.95, nesterov=True, weight_decay=0.1,
    scale_mode=2,                    # 对齐 torch "original"
    scale_shape=None,                # 分片状态传全局 (m,n)
    ns_steps=5, ns_eps=1e-7, ns_coefficients=None,
)
```

- 输入会转 fp64 计算，不原地修改；
- 3-D 输入按矩阵批处理，与逐矩阵循环数值一致；
- `scale_shape=(m,n)` 对应算子的 `scale_m`/`scale_n`，分片状态传全局形状；
- 自定义 schedule 长度必须是 3 的倍数；步数超出时重复最后一组；
- 自检：`python3 -I golden_muon.py`。
