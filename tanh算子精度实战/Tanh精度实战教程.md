# Tanh 精度实战：SIMD 基础篇与 fp32 / SIMT 进阶篇

> 一个常见的逐元素算子，两级任务：
> **基础篇**——2D 形状、bf16、手写 SIMD 指令；
> **进阶篇**——fp32，以及用 SIMT 线程模型重写。
> 主题不是跑多快，而是：**同一份公式，在不同 dtype 和不同编程模型下会错成什么样，
> 以及一个固定的 1e-3 阈值为什么既可能太严、又可能太松。**

> 实测环境：Ascend 950DT（`Ascend950DT_9574`）、CANN 9.3.0、torch_npu 2.10.0、
> tilelang 0.1.16+git37d66396。原始 AscendC 算子位于 `/home/y00936642/TanhCustom`。

| 文件 | 定位 |
|---|---|
| `tanh_simd_2d.py` | 基础篇参考实现：2D、bf16、`T.SimdVF` + `T.simd.*` 显式指令 |
| `tanh_advanced.py` | 进阶篇：fp32 + SIMD、bf16/fp32 + SIMT（可用硬件 `T.tanh`） |
| `test_tanh_accuracy.py` | 两篇共用的一套精度指标与断言 |

---

## 一、任务书

### 1.1 基础篇（必做）

实现 `Y = tanh(X)`：

| 项 | 要求 |
|---|---|
| 形状 | 严格 2D：`X` 为 `(M, N)`，输出同形 |
| dtype | bf16 输入、bf16 输出 |
| 编程模型 | SIMD 显式指令：`with T.SimdVF():` + `T.simd.vld/vcvt/vexp/vdiv/vsts` |
| 计算精度 | 不限制，但不能改变输入输出 dtype |
| 验收 | 见第五节；参考实现必须通过 `test_tanh_accuracy.py` |

不允许使用 `T.SimtVF`、`T.Parallel` 或 `T.tanh`——这些属于进阶篇。

### 1.2 进阶篇（选做）

1. **fp32**：输入输出换成 fp32，重复基础篇的验收；
2. **SIMT**：用 `T.SimtVF(threads)` + `T.Parallel` 重写，允许使用硬件 `T.tanh`。

两个方向可以组合：fp32+SIMD、bf16+SIMT、fp32+SIMT 都在 `tanh_advanced.py` 里。

### 1.3 为什么偏偏卡这三件事

- **2D**：真实算子的自然形状。`M` 映射到 AI Core，`N` 映射到行内向量分块，
  两级并行都很清楚；
- **bf16**：LLM 里最常见的激活 dtype。它和 fp16 的指数范围、尾数宽度都不同，
  精度结论不能照搬；
- **SIMD 显式指令**：逼学生理解 2048-bit 向量寄存器、lane 数、mask、
  `part` 选择这些底层事实。理解了这些，再切到 SIMT 只是换一种“谁来做分 lane”的表达。

---

## 二、先理解向量寄存器

Ascend 的一条向量指令作用于一个 **2048-bit** 的向量寄存器：

| dtype | 每寄存器 lane 数 | 说明 |
|---|---|---|
| bf16 / fp16 | 2048 / 16 = **128** | 16 位一个元素 |
| fp32 | 2048 / 32 = **64** | 32 位一个元素 |

这带来基础篇最核心的一步：**bf16 数据要拆成两个 fp32 寄存器来算**。

```text
        bf16 寄存器（128 lane）
        ┌───────────────────────┐
        vcvt(part=0)   vcvt(part=1)
        ↓                       ↓
  fp32 寄存器 (64 lane)   fp32 寄存器 (64 lane)
        ↓                       ↓
   算 exp/div             算 exp/div
        ↓                       ↓
        vcvt(→bf16, part=0)  vcvt(→bf16, part=1)
        └──────── vadd ────────┘
                    ↓
              bf16 寄存器（128 lane）
```

两个细节来自实测：

- `vcvt(..., part=0)` 把低 64 个数升到 fp32，`part=1` 取高 64 个；
- 反过来窄化时，`part=0/1` 只写对应半寄存器，另一半按 `MODE_ZEROING` 置 0，
  所以两半用 `vadd` 拼回去是安全的（0 + x = x）。这与
  `examples/ascend/flashmla/kernel.py` 里的做法一致。

mask 也按元素宽度建：`pset(16)` 给 bf16，`pset(32)` 给 fp32。

---

## 三、基础实现逐段读

### 3.1 骨架

```python
with T.Kernel(rows) as bx:                      # 一行一个 AI Core
    x = T.alloc_shared((cols,), DTYPE)          # 整行搬进 UB
    y = T.alloc_shared((cols,), DTYPE)
    T.copy(X[bx, 0:cols], x)

    with T.SimdVF():                            # 从这里开始是显式 SIMD
        m16 = T.simd.pset(16)
        m32 = T.simd.pset(32)
        for c in T.serial(cols // 128):
            v = T.simd.vld(x[c * 128])          # 128 个 bf16
            lo = T.simd.vcvt(v, "float32", m16, part=0)
            hi = T.simd.vcvt(v, "float32", m16, part=1)
            ...
            T.simd.vsts(y[c * 128], T.simd.vadd(y_lo, y_hi, m16), m16)

    T.copy(y, Y[bx, 0:cols])
```

和 `examples/ascend/example_vecadd.py` 的 SIMD 分支是同一个模板：搬运用 `T.copy`，
计算区用 `T.SimdVF`，循环里自己决定每轮处理多少个 lane。

### 3.2 为什么必须升到 fp32

有两个独立原因，缺一不可：

1. **指令层面**：CANN 9.3 的 CCE 向量指令里，`exp`、`neg`、`div` 没有 bf16 重载。
   在 bf16 上直接写 `T.simd.vexp` 会得到编译错误
   （`no matching function for call to 'asc_exp'`），所以 bf16 数据必须 `vcvt` 到 fp32；
2. **数值层面**：bf16 只有 7 位显式尾数。近零处 `e^x − e^(-x)` 是两个接近 1 的数相减，
   升 fp32 后绝对误差约 `1e-7`；如果留在 bf16，这个误差会直接吃掉结果的有效位。

### 3.3 两条公式

```text
exp:    tanh(x) = (e^x − e^(-x)) / (e^x + e^(-x))
stable: tanh(x) = sign(x) · (1 − e^(−2|x|)) / (1 + e^(−2|x|))
```

`exp` 就是原始 AscendC 算子的写法，也最容易理解；它的硬边界是 `e^x` 的上溢：

| 计算 dtype | 最大有限值 | 上溢阈值 ln(max) |
|---|---|---|
| fp16 | 65504 | **11.09** |
| fp32 / bf16 | ≈3.4e38 | **88.72** |

超过阈值后 `exp(x) = inf`，分子分母都是 `inf`，结果是 **NaN**。

`stable` 把指数压到 `e^(−2|x|) ∈ (0, 1]`，不存在上溢；`x = ±inf` 时指数是 0，
输出 ±1；`x = NaN` 时输出 NaN。代价是近零处 `1 − e^(−2|x|)` 仍有抵消，
这一点第四节会量化。

### 3.4 主机侧：只支持 2D

`tanh_simd()` 显式拒绝非 2D 输入和非法 dtype。列方向不是 128 的整数倍时补零：

```python
padded_cols = (cols + 127) // 128 * 128
padded = torch.zeros(rows, padded_cols, ...)
padded[:, :cols] = x
...
return out[:, :cols].contiguous()
```

补零合法只因为 **`tanh(0) = 0`，0 是单位元**。换成 `exp`、`rsqrt` 这类算子就不能这么做，
这是练习 2 的内容。

### 3.5 stable 分支里为什么有 `vsel`

stable 公式只给了 `|tanh(x)|`，符号要单独补。SIMD 版的做法是：

```python
neg = T.simd.vcmps(xf, 0.0, m32, op="lt")      # x < 0 的 lane
out = T.simd.vsel(T.simd.vneg(r, m32), r, neg) # mask 为真取 -r，否则取 r
```

`vsel(src0, src1, mask)` 的语义是 `mask ? src0 : src1`。这样写丢失了 `-0.0` 的符号，
与 `exp` 公式的行为一致；ULP 统计里 ±0 不做区分。

---

## 四、精度坐标系：bf16 / fp16 / fp32

### 4.1 尾数与 ULP

`tanh(x)` 的输出落在 `(-1, 1)`，最大量级在 `[0.5, 1)` 区间：

| 输出 dtype | 显式尾数 | `[0.5,1)` 的 ULP | `1e-3` 相当于 |
|---|---|---|---|
| fp16 | 10 位 | 4.88e-4 | ≈ 2 ULP |
| bf16 | 7 位 | **3.91e-3** | **≈ 0.26 ULP** |
| fp32 | 23 位 | 5.96e-8 | ≈ 1.7e4 ULP |

这张表是后面所有争论的根源：**同一个 1e-3，在 fp16 上大致是“1~2 个 ULP”，
在 bf16 上比一个 ULP 还小，在 fp32 上则比一个 ULP 大四个数量级。**

### 4.2 近零抵消

`x` 很小时，`e^x` 和 `e^-x` 都接近 1。fp32 的机器精度是 `2^-24 ≈ 6e-8`，
所以分子 `e^x − e^-x` 的绝对误差约为 `1e-7`，与输出 dtype 无关。

后果是：**绝对误差一直很小，但相对误差（ULP）在 `x → 0` 时爆炸**。
实测 `1e-8 ~ 1e-2` 分布上：

```text
simd/bf16/exp    max_abs = 5.96e-08，max_ulp = 13061
simd/fp32/exp    max_abs = 6.52e-08，max_ulp = 855971060
```

这也是为什么 `stable` 公式并不能救近零——它只是把上溢换成了另一种抵消。
真正解决近零的是硬件 `tanh`（第八节）。

### 4.3 非有限值

| 输入 | exp 公式 | stable | 硬件 `T.tanh` |
|---|---|---|---|
| `NaN` | NaN | NaN | NaN |
| `+Inf` | **NaN**（`inf − inf`） | +1 | +1 |
| `-Inf` | **NaN** | -1 | -1 |

exp 公式连 `tanh(+inf) = 1` 这个基本语义都保不住。实测八种实现里，
只有 `stable` 和硬件 `tanh` 的三项特殊值全部正确。

---

## 五、golden 与验收

### 5.1 golden 必须独立，而且必须按输出 dtype 舍入

正确做法：

```python
ref = torch.tanh(x_in.double()).to(x_in.dtype)   # CPU fp64 真值 → 正确舍入
```

两个坑：

1. **不要用被测公式造 golden**。原始 `gen_data.py` 就是
   `(np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))`，而且让 `np.exp` 在 fp16 上
   逐步量化。这样造出的 golden 和实现共享同一个公式缺陷，测试发现不了溢出，
   而且 golden 自己就带几千 ULP 的误差；
2. **golden 必须舍入到输出 dtype**。如果拿未舍入的 fp64 真值去和一个正确的 bf16
   实现比，**40.4%** 的元素会超过 1e-3——这些“误差”全部来自 bf16 量化本身。
   原始工程的 golden 是在 fp16 里算的，所以在 dtype 这一点上没有犯这个错。

### 5.2 ULP 用位模式算

把浮点位模式映射成单调整数，键差就是 ULP 距离：

```python
b = bits.to(torch.int32) & 0xFFFF
sign = (b & 0x8000) != 0
mag = b & 0x7FFF
key = torch.where(sign, 0x8000 - mag, 0x8000 + mag)
ulp = (key(y) - key(ref)).abs()
```

fp32 把 16 位换成 32 位同理。不要用 `|y−ref| / ulp` 估——`ulp` 随指数变化，
在跨数量级分布上会算错。

### 5.3 原始 1e-3 验收的问题

`AclNNInvocation/scripts/verify_result.py` 的判定是：

```text
atol 通过： |y − golden| <= 1e-3
rtol 通过： |y − golden| / (max(|y|, |golden|) + 1e-3) <= 1e-3
整体通过： 任一条件的失败比例 <= 0.1%
```

三个问题：

1. **阈值没有跟 dtype 绑定**。在 bf16 输出上，`1e-3` 小于半个 ULP：
   一个“每个元素都差 1 ULP”的实现，实测 **91.5%** 的元素会失败——
   它会误伤一个完全合理的实现。反过来在 fp32 输出上，`1e-3` 约等于
   1.7e4 ULP，`max_ulp` 是 2 还是 16000 都能通过，完全失去了区分能力；
2. **近零处相对误差无意义**。`y = 1e-8` 时允许 `1e-3` 的绝对误差，相对误差是 `10^5`；
3. **不判 NaN/Inf**。exp 公式在大值上输出 NaN，这条判据只能靠“NaN 参与比较恒为 False”
   间接抓到，而 `+Inf` 的语义错误完全看不出来。

### 5.4 推荐的判据组合

本目录的测试用四条一起判：

| 维度 | 判据 | 抓什么 |
|---|---|---|
| 有限值精度 | `max_ulp <= 1`（bf16）/ `<= 2`（fp32 硬件 tanh） | 公式误差、抵消、双重舍入 |
| 绝对误差 | `max_abs <= 1e-3` | 近零、大值 |
| 非有限值 | NaN/Inf 与真值逐元素一致 | 上溢、特殊值语义 |
| 分布覆盖 | 原始分布 + 大值 + 近零 + 边界 + 特殊值 | 定义域漏洞 |

---

## 六、基础篇实测

每个用例 65536 个样本，形状 `(128, 512)`；真值为 CPU fp64 `torch.tanh`
正确舍入到 bf16。

| case | 公式 | max_abs | max_ulp | 0-ULP 占比 | 非有限值不符 | 原 1e-3 | NaN |
|------|------|---------|---------|------------|--------------|---------|-----|
| orig U(-3,3) | exp | 0.000e+00 | 0 | 100.0% | 0 | pass | 0 |
| orig U(-3,3) | stable | 0.000e+00 | 0 | 100.0% | 0 | pass | 0 |
| U(-1,1) | exp | 0.000e+00 | 0 | 100.0% | 0 | pass | 0 |
| U(-1,1) | stable | 0.000e+00 | 0 | 100.0% | 0 | pass | 0 |
| normal(0,1) | exp | 5.960e-08 | 1 | 100.0% | 0 | pass | 0 |
| normal(0,1) | stable | 0.000e+00 | 0 | 100.0% | 0 | pass | 0 |
| logmag 1e-4..1e4 | exp | 0.000e+00 | 0 | 100.0% | 16891 | FAIL | 16891 |
| logmag 1e-4..1e4 | stable | 0.000e+00 | 0 | 100.0% | 0 | pass | 0 |
| U(-100,100) | exp | 0.000e+00 | 0 | 100.0% | 7370 | FAIL | 7370 |
| U(-100,100) | stable | 0.000e+00 | 0 | 100.0% | 0 | pass | 0 |
| near0 1e-8..1e-2 | exp | 5.960e-08 | 13061 | 54.7% | 0 | pass | 0 |
| near0 1e-8..1e-2 | stable | 1.863e-08 | 12933 | 62.1% | 0 | pass | 0 |
| edges | exp | 1.001e-08 | 12844 | 90.0% | 18720 | FAIL | 18720 |
| edges | stable | 1.001e-08 | 12844 | 92.9% | 0 | pass | 0 |

读表：

1. **在定义域内，bf16 输出的 exp 公式是精确的**：`U(-3,3)`、`U(-1,1)` 全部 0 ULP。
   原因是 fp32 中间结果的误差远小于 bf16 的半个 ULP，双重舍入几乎不会发生；
2. **`|x| > 88.72` 直接 NaN**：`U(-100,100)` 有 7370 个样本越界（11.2%），
   `logmag` 有 16891 个。原始算子只测过 `U(-3,3)`，正好落在安全区；
3. **近零区 ULP 上万，但绝对误差只有 1e-8**：`1e-3` 的 atol 完全兜住，
   于是验收显示 pass——这正是“固定阈值”掩盖问题的典型；
4. **edges 用例里的 12844 ULP 也来自 ±1e-8、±1e-4 这些近零边界值**，
   不是大值出了问题。

---

## 七、进阶一：fp32

fp32 版反而更短：一个寄存器就是 64 个数，不需要 `vcvt` 升宽/窄化。

```python
with T.SimdVF():
    m32 = T.simd.pset(32)
    for c in T.serial(cols // 64):
        v = T.simd.vld(x[c * 64])
        ep = T.simd.vexp(v, m32)
        en = T.simd.vexp(T.simd.vneg(v, m32), m32)
        out = T.simd.vdiv(T.simd.vsub(ep, en, m32),
                          T.simd.vadd(ep, en, m32), m32)
        T.simd.vsts(y[c * 64], out, m32)
```

实测（同一批输入、同一批用例）：

| case | 实现 | max_abs | max_ulp | 0-ULP 占比 | 原 1e-3 |
|------|------|---------|---------|------------|---------|
| orig U(-3,3) | fp32/simd/exp | 1.192e-07 | 4908 | 40.0% | pass |
| orig U(-3,3) | fp32/simd/stable | 1.192e-07 | 1094 | 49.6% | pass |
| orig U(-3,3) | fp32/simt/tanh | 1.192e-07 | **2** | 82.0% | pass |
| normal(0,1) | fp32/simd/exp | 1.192e-07 | 16315 | 40.7% | pass |
| normal(0,1) | fp32/simt/tanh | 1.192e-07 | 2 | 66.3% | pass |
| logmag 1e-4..1e4 | fp32/simd/exp | 1.192e-07 | 6367 | 30.1% | FAIL（16892 NaN） |
| logmag 1e-4..1e4 | fp32/simt/tanh | 1.192e-07 | 2 | 91.5% | pass |
| U(-100,100) | fp32/simd/exp | 1.192e-07 | 204 | 93.4% | FAIL（7386 NaN） |
| U(-100,100) | fp32/simt/tanh | 5.960e-08 | 2 | 99.5% | pass |
| near0 1e-8..1e-2 | fp32/simd/exp | 6.519e-08 | 8.56e8 | 0.1% | pass |
| near0 1e-8..1e-2 | fp32/simt/tanh | 9.313e-10 | **1** | 100.0% | pass |

结论很反直觉：

- **bf16 输出把 exp 公式的误差藏起来了**（0 ULP），
  **换到 fp32 输出，同一个公式立刻暴露**：常规分布上就有 4908~16315 ULP；
- 但原始 `1e-3` 验收对它们**全部放行**——因为绝对误差只有 `1e-7`，
  远小于 `1e-3`。阈值太松，无法区分“硬件 tanh 的 2 ULP”和“公式的 1.6 万 ULP”；
- 硬件 `T.tanh` 在 fp32 上是 **2 ULP**，不是 0。这是近似函数的正常误差，
  验收写 `<= 2 ULP` 才是对的；bf16 输出上它才是 0 ULP（输出粒度更粗）。

---

## 八、进阶二：SIMT

SIMT 版不再手写 lane：`T.SimtVF(threads)` 开一组线程，`T.Parallel` 把行内元素分给它们。

```python
with T.Kernel(rows) as bx:
    x = T.alloc_shared((cols,), dtype)
    y = T.alloc_shared((cols,), dtype)
    T.copy(X[bx, 0:cols], x)
    with T.SimtVF(threads=512):
        for i in T.Parallel(cols):
            xf = T.Cast("float32", x[i])
            y[i] = T.Cast(dtype, T.tanh(xf))   # 硬件 tanh
    T.copy(y, Y[bx, 0:cols])
```

`T.Parallel` 会自动处理“列数不是线程数整数倍”的尾段，所以 SIMT 版不需要 padding。
`algo="exp"` 则把 `T.tanh(xf)` 换回 exp 公式，用于对照。

实测：

| case | bf16/simt/exp | bf16/simt/tanh | fp32/simt/tanh |
|---|---|---|---|
| orig U(-3,3) | 0 ULP | **0 ULP** | 2 ULP |
| logmag 1e-4..1e4 | NaN 16891 | **0 ULP** | 2 ULP |
| U(-100,100) | NaN 7370 | **0 ULP** | 2 ULP |
| near0 1e-8..1e-2 | 13061 ULP | **0 ULP** | 1 ULP |
| edges | NaN 18720 | **0 ULP** | 1 ULP |

特殊值八种实现全测了一遍，只有 `stable` 和硬件 `tanh` 的结果是：

```text
tanh(NaN) = NaN，tanh(+Inf) = +1，tanh(-Inf) = -1
```

padding 路径：`(64, 200)` 的 bf16 输入补到 256 列，输出 shape 不变，`max_ulp = 0`。

SIMD 与 SIMT 的对照：

- `bf16 + exp` 两条路径的指标完全相同（0 ULP，同一批 NaN），说明 SIMT 只是
  换了一种表达分 lane 的方式，数值语义没有漂移；
- 差别在硬件能力：SIMD 指令集里没有 `vtanh`，想用硬件 tanh 只能走 SIMT 的 `T.tanh`；
- 写 SIMT 的代价是放弃对 lane 的显式控制，好处是代码短、可用高层指令。

---

## 九、误差机制小结

| 机制 | 触发条件 | 表现 | 对策 |
|---|---|---|---|
| 指数上溢 | exp 公式；fp16 `\|x\|>11.09`，fp32/bf16 `\|x\|>88.72` | `inf/inf = NaN` | stable 公式或硬件 tanh |
| 近零抵消 | `e^x − e^-x` 或 `1 − e^-2\|x\|` | 绝对误差 ~1e-7，ULP 上万 | 硬件 tanh；或近零直接返回 x |
| 输出量化 | bf16 只有 7 位显式尾数 | `[0.5,1)` 的 ULP 达 3.9e-3 | 验收用 ULP，不要用固定 atol |
| 双重舍入 | fp32 结果再舍入到 bf16 | 偶发 1 ULP | 判据留 1 ULP 余量 |
| 特殊值 | exp 公式遇到 ±Inf | +Inf 输出 NaN | 单独判 NaN/Inf |

---

## 十、把样例变成作业

1. **bf16 直算**：去掉 `vcvt`，直接在 bf16 上写 `T.simd.vexp` 和 `T.simd.vdiv`，
   记录编译错误；再试 `T.SimtVF` 下的 bf16 `T.exp`，看看是编译失败还是自动升精度，
   并用 ULP 表说明为什么不能留在 bf16。
2. **补零的合法性**：把 tanh 换成 `exp`，验证“补零 → 切回”为什么不再成立，
   给出两种正确写法（mask 或尾块单独处理）。
3. **近零恒等分支**：当 `|x| < 2^-7` 时直接输出 `x`（此时 `tanh(x) ≈ x`），
   重跑近零用例，看 ULP 从 13061 降到多少；解释阈值怎么选。
4. **fp32 的 2 ULP**：解释为什么 fp32 输出上硬件 tanh 是 2 ULP 而不是 0，
   并构造一组输入让 `stable` 与 `tanh` 相差超过 1000 ULP。
5. **SIMT 参数**：把 `threads` 从 512 改成 128 / 1024，确认数值结果不变，
   并观察编译出的 `T.Parallel` 如何切分列。
6. **通用形状**：去掉 2D 限制，把 `(M, N)` 推广到任意 N（含非 128 倍数），
   比较 padding、mask、尾块三种方案。
7. **工程化**：参照 `/home/y00936642/ops-tilelang` 的组织方式
   （`xxx.py` 对外接口 + `xxx_kernel.py` 计算核 + `tests/`），
   把本样例拆成同样结构。

---

## 十一、延伸阅读

- `/home/y00936642/TanhCustom` —— 原始 AscendC 算子（fp16、8 核、8 tile、双缓冲）；
- `examples/ascend/example_vecadd.py` —— 同一份代码里同时给出 SIMD 和 SIMT 两种写法；
- `examples/ascend/example_rmsnorm.py` —— 逐元素 + 归约的组合；
- `/home/y00936642/ops-tilelang/src/cann_ops_tilelang/` —— 工业级算子仓：
  `attention/rope_kernel.py`、`sampling/prompt_logprobs_kernel.py` 等都有 `T.SimtVF` 的真实用法；
  对应测试在 `tests/` 下，可以对照本目录的测试结构；
- `docs/programming_guides/language_basics.md` —— `T.Parallel`、`T.copy` 的语义；
- IEEE 754 / bf16 舍入规则 —— 理解 ULP 和“正确舍入”的出发点。
