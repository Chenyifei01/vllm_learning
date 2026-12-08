# Sinh 精度实战：SIMD 基础篇与 fp32 / SIMT 进阶篇

> `sinh(x) = (e^x − e^(-x)) / 2`。比 tanh 少一个除法、少一个“稳定式”分支，
> 适合做第一道 SIMD 题；但它的**值域无界**，会带来两类新问题：
> **上溢窗口**和**近零抵消**。
> 主题仍然是：同一份公式，在不同 dtype 和不同编程模型下会错成什么样，
> 以及固定阈值验收为什么既可能太严、又可能太松。

> 实测环境：Ascend 950DT（`Ascend950DT_9574`）、CANN 9.3.0、torch_npu 2.10.0、
> tilelang 0.1.16+git37d66396。

| 文件 | 定位 |
|---|---|
| `sinh_simd_2d.py` | 基础篇参考实现：2D、bf16、`T.SimdVF` + `T.simd.*` 显式指令 |
| `sinh_advanced.py` | 进阶篇：fp32 + SIMD、bf16/fp32 + SIMT |
| `test_sinh_accuracy.py` | 两篇共用的一套精度指标与断言 |
| `Sinh算子实验文档.md` | 实验手册：算子定义、API 定义、操作步骤、报告要求 |

---

## 一、任务书

### 1.1 基础篇（必做）

实现 `Y = sinh(X)`：

| 项 | 要求 |
|---|---|
| 形状 | 严格 2D：`X` 为 `(M, N)`，输出同形 |
| dtype | bf16 输入、bf16 输出 |
| 编程模型 | SIMD 显式指令：`with T.SimdVF():` + `T.simd.vld/vcvt/vexp/vsub/vmuls/vsts` |
| 计算精度 | 不限制，但不能改变输入输出 dtype |
| 验收 | 见第六节；参考实现必须通过 `test_sinh_accuracy.py` |

不允许使用 `T.SimtVF`、`T.Parallel`——这些属于进阶篇。

### 1.2 进阶篇（选做）

1. **fp32**：输入输出换成 fp32，重复基础篇的验收；
2. **SIMT**：用 `T.SimtVF(threads)` + `T.Parallel` 重写。

注意：Ascend 后端没有 sinh 的硬件指令，两条路线的数学部分都是 fp32 exp，
区别只在“谁来做分 lane”。

### 1.3 为什么偏偏卡这三件事

- **2D**：真实算子的自然形状。`M` 映射到 AI Core，`N` 映射到行内向量分块；
- **bf16**：LLM 里最常见的激活 dtype，尾数和指数范围都要求单独分析；
- **SIMD 显式指令**：逼学生理解 2048-bit 向量寄存器、lane 数、mask、
  `part` 选择这些底层事实。

---

## 二、先理解向量寄存器

Ascend 的一条向量指令作用于一个 **2048-bit** 的向量寄存器：

| dtype | 每寄存器 lane 数 | 说明 |
|---|---|---|
| bf16 / fp16 | 2048 / 16 = **128** | 16 位一个元素 |
| fp32 | 2048 / 32 = **64** | 32 位一个元素 |

所以 bf16 数据要拆成两个 fp32 寄存器来算：

```text
        bf16 寄存器（128 lane）
        ┌───────────────────────┐
        vcvt(part=0)   vcvt(part=1)
        ↓                       ↓
  fp32 寄存器 (64 lane)   fp32 寄存器 (64 lane)
        ↓                       ↓
    算 exp/x2               算 exp/x2
        ↓                       ↓
        vcvt(→bf16, part=0)  vcvt(→bf16, part=1)
        └──────── vadd ────────┘
                    ↓
              bf16 寄存器（128 lane）
```

两个来自实测的细节：

- `vcvt(..., part=0)` 把低 64 个数升到 fp32，`part=1` 取高 64 个；
- 反过来窄化时，`part=0/1` 只写对应半寄存器，另一半按 `MODE_ZEROING` 置 0，
  所以两半用 `vadd` 拼回去是安全的（0 + x = x）。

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

### 3.2 每个 64-lane 的数学

```python
ep = T.simd.vexp(xf, m32)                       # e^x
en = T.simd.vexp(T.simd.vneg(xf, m32), m32)     # e^-x
out = T.simd.vmuls(T.simd.vsub(ep, en, m32), 0.5, m32)
```

整道题只有 5 条向量指令：两次 `vexp`、一次 `vneg`、一次 `vsub`、一次 `vmuls`。
和 tanh 相比少了 `vdiv`，也没有 `stable`/`vsel` 分支。

### 3.3 为什么必须升到 fp32

两个独立原因：

1. **指令层面**：CANN 9.3 的 CCE 向量指令里，`exp`、`neg` 没有 bf16 重载。
   在 bf16 上直接写 `T.simd.vexp` 会得到编译错误
   （`no matching function for call to 'asc_exp'`），所以 bf16 数据必须 `vcvt` 到 fp32；
2. **数值层面**：bf16 只有 7 位显式尾数。近零处 `e^x − e^(-x)` 是两个接近 1 的数相减，
   升 fp32 后绝对误差约 `1e-7`；留在 bf16 会直接吃掉有效位。

### 3.4 主机侧：只支持 2D

`sinh_simd()` 显式拒绝非 2D 输入和非法 dtype。列方向不是 128 的整数倍时补零：

```python
padded_cols = (cols + 127) // 128 * 128
padded = torch.zeros(rows, padded_cols, ...)
padded[:, :cols] = x
...
return out[:, :cols].contiguous()
```

补零合法只因为 **`sinh(0) = 0`，0 是单位元**。换成 `exp` 这类算子就不能这么做。

---

## 四、值域与上溢窗口

sinh 的值域是整条实轴，不是 `(-1, 1)`：

| 计算 dtype | 最大有限值 | `e^x` 上溢点 ln(max) | `sinh(x)` 上溢点 ln(2·max) |
|---|---|---|---|
| fp16 | 65504 | **11.09** | **11.78** |
| fp32 / bf16 | ≈3.4028e38 | **88.72** | **89.41** |

于是有两条不同的“越界”：

1. **`|x| > 89.41`**：`sinh(x)` 本身超过 fp32/bf16 的表示范围，
   **正确结果就是 `inf`**。这不是 bug，验收必须认；
2. **`88.72 < |x| < 89.41`**：`sinh(x)` 仍然可表示，但公式里的 `e^x` 先溢出了，
   输出 `inf` 而真值有限。**这才是公式的误差窗口。**

实测窗口确实存在：

```text
edges 用例（30 个边界值循环）：8736 个非有限值不符（占 13.3%）
U(-100,100)（bf16 输入）：315 个；fp32 输入：436 个
```

`edges` 里每个窗口值（±88.8、±89）各出现 1/30，四个值正好 13.3%。bf16 输入
在 89 附近只有 0.5 的间距，窗口内的值大多被量化到 89.0，所以数量比 fp32 少。

**sinh 没有 tanh 那样的“稳定式”**：只要公式里出现 `e^x`，阈值就是 88.72。
一个可行的改进是把缩放吸收进指数：

```text
sinh(x) = e^(x−ln2) − e^(−x−ln2)
```

这样阈值正好推到 89.41（练习 1）。但再往后就没办法了——结果本身已经溢出。

---

## 五、近零抵消与特殊值

### 5.1 近零抵消

`x` 很小时，`e^x` 和 `e^(-x)` 都接近 1。fp32 的机器精度是 `2^-24 ≈ 6e-8`，
所以分子 `e^x − e^(-x)` 的绝对误差约为 `1e-7`，与输出 dtype 无关。

实测 `1e-8 ~ 1e-2` 分布：

```text
simd/bf16    max_abs = 5.96e-08，max_ulp = 13061
simd/fp32    max_abs = 6.43e-08，max_ulp = 855971060
```

绝对误差一直很小，但相对误差（ULP）在 `x → 0` 时爆炸。这是“绝对值合格、
相对值不合格”的典型；有没有危害取决于下游怎么用。

### 5.2 特殊值

| 输入 | 输出 | 公式行为 |
|---|---|---|
| `NaN` | NaN | `e^NaN` 传播 |
| `+Inf` | +Inf | `inf − 0` |
| `-Inf` | -Inf | `0 − inf` |

和 tanh 不同，sinh 的 exp 公式**天然满足**特殊值语义，不需要额外分支。
实测四条实现（bf16/fp32 × SIMD/SIMT）全部正确。

---

## 六、golden 与验收

### 6.1 golden

```python
ref = torch.sinh(x_in.double()).to(x_in.dtype)   # CPU fp64 真值 → 正确舍入
```

两条规则：

1. **不要用被测公式造 golden**，否则公式的缺陷在 golden 里也存在；
2. **golden 必须舍入到输出 dtype**，否则量化误差会被算成实现误差。

### 6.2 ULP 用位模式算

```python
b = bits.to(torch.int32) & 0xFFFF
sign = (b & 0x8000) != 0
mag = b & 0x7FFF
key = torch.where(sign, 0x8000 - mag, 0x8000 + mag)
ulp = (key(y) - key(ref)).abs()
```

fp32 换 32 位同理。不要用 `|y−ref| / ulp` 估——`ulp` 随指数变化。

### 6.3 固定 1e-3 阈值的问题

本样例把常见的 `atol=rtol=1e-3 + 0.1% 放行` 直接拿来对照，暴露三个结构性缺陷：

1. **正确结果也可能判失败**。`sinh(100)` 的真值就是 `inf`，实现也输出 `inf`，
   但 `|inf − inf| = NaN`，任何 atol/rtol 比较都过不了。测试里专门验证了这一点：
   ```text
   固定 1e-3 对“双方都是 inf”的正确结果判定：FAIL
   ```
2. **近零处相对误差无意义**。`y = 1e-8` 时允许 `1e-3` 的绝对误差，相对误差是 `10^5`；
3. **绝对误差不随量级缩放**。sinh 的输出可以到 `1e38`，此时一个 fp32 ULP
   就是 `1.01e31`；`max_abs=1e31` 听起来吓人，其实只差 1 个 ULP。

### 6.4 推荐的判据组合

| 维度 | 判据 | 抓什么 |
|---|---|---|
| 有限值精度 | `max_ulp <= 1`（bf16）；fp32 报告数值 | 公式误差、抵消、双重舍入 |
| 相对误差 | `rel <= 1e-3`（有限值） | 大量级 |
| 非有限值 | NaN/Inf 与真值**逐元素一致** | 上溢、特殊值 |
| 分布覆盖 | 安全区 + 上溢窗口 + 近零 + 边界 | 定义域漏洞 |

关键是把非有限值**从算术比较里拿出来**，单独判类型。

---

## 七、基础篇实测

每个用例 65536 个样本，形状 `(128, 512)`；真值为 CPU fp64 `torch.sinh`
正确舍入到 bf16。SIMD 与 SIMT 的 bf16 结果逐位相同，下表两列合并。

| case | max_abs | max_ulp | 0-ULP 占比 | 非有限值不符 | 固定 1e-3 | inf |
|------|---------|---------|------------|--------------|-----------|-----|
| orig U(-3,3) | 0.000e+00 | 0 | 100.0% | 0 | pass | 0 |
| U(-1,1) | 0.000e+00 | 0 | 100.0% | 0 | pass | 0 |
| normal(0,1) | 5.960e-08 | 1 | 100.0% | 0 | pass | 0 |
| logmag 1e-4..1e4 | 0.000e+00 | 0 | 100.0% | 23 | FAIL | 16891 |
| U(-100,100) | 0.000e+00 | 0 | 100.0% | 315 | FAIL | 7370 |
| near0 1e-8..1e-2 | 5.960e-08 | 13061 | 54.7% | 0 | pass | 0 |
| edges | 1.001e-08 | 12844 | 90.0% | 8736 | FAIL | 21840 |

读表：

1. **定义域内是精确的**：`U(-3,3)`、`U(-1,1)` 全部 0 ULP，`normal` 最多 1 ULP。
   fp32 中间结果的误差远小于 bf16 的半个 ULP；
2. **上溢窗口是唯一的结构性错误**：`U(-100,100)` 的 315 个不符、`edges` 的
   8736 个不符，都落在 88.72~89.41；
3. **近零 ULP 上万，但绝对误差只有 1e-8**，固定阈值显示 pass；
4. `edges` 的 12844 ULP 来自 ±1e-8、±1e-4，不是大值。

---

## 八、进阶一：fp32

fp32 版更短：一个寄存器就是 64 个数，不需要 `vcvt` 升宽/窄化。

```python
with T.SimdVF():
    m32 = T.simd.pset(32)
    for c in T.serial(cols // 64):
        v = T.simd.vld(x[c * 64])
        ep = T.simd.vexp(v, m32)
        en = T.simd.vexp(T.simd.vneg(v, m32), m32)
        out = T.simd.vmuls(T.simd.vsub(ep, en, m32), 0.5, m32)
        T.simd.vsts(y[c * 64], out, m32)
```

实测：

| case | max_abs | max_ulp | 0-ULP 占比 | 非有限值不符 | 固定 1e-3 |
|------|---------|---------|------------|--------------|-----------|
| orig U(-3,3) | 9.537e-07 | 4908 | 62.7% | 0 | pass |
| U(-1,1) | 1.192e-07 | 8159 | 45.2% | 0 | pass |
| normal(0,1) | 1.907e-06 | 16315 | 52.2% | 0 | pass |
| logmag 1e-4..1e4 | 1.014e+31 | 6367 | 33.8% | 28 | FAIL |
| U(-100,100) | 1.014e+31 | 204 | 85.4% | 436 | FAIL |
| near0 1e-8..1e-2 | 6.426e-08 | 8.56e8 | 0.1% | 0 | pass |
| edges | 4.470e-08 | 8.42e8 | 70.0% | 8736 | FAIL |

两个要点：

- **bf16 输出把公式误差藏起来了**（0 ULP），换到 fp32 输出，同一个公式在常规分布
  上就有 4908~16315 ULP。硬件没有 sinh，公式误差就是最终误差；
- `max_abs = 1.014e+31` 出现在 `|y| ≈ 1.7e38`，而该量级的 1 个 fp32 ULP
  正好是 `2^103 ≈ 1.014e31`——**绝对误差 1e31 其实只是 1 ULP**。
  这也说明为什么判据不能只看绝对值。

---

## 九、进阶二：SIMT

SIMT 版不再手写 lane：`T.SimtVF(threads)` 开一组线程，`T.Parallel` 把行内元素分给它们。

```python
with T.Kernel(rows) as bx:
    x = T.alloc_shared((cols,), dtype)
    y = T.alloc_shared((cols,), dtype)
    T.copy(X[bx, 0:cols], x)
    with T.SimtVF(threads=512):
        for i in T.Parallel(cols):
            xf = T.Cast("float32", x[i])
            y[i] = T.Cast(dtype, (T.exp(xf) - T.exp(-xf)) * 0.5)
    T.copy(y, Y[bx, 0:cols])
```

`T.Parallel` 会自动处理“列数不是线程数整数倍”的尾段，所以 SIMT 版不需要 padding。
实测 SIMD 与 SIMT 的 bf16 输出在 `U(-1,1)` 上**逐位相同**，指标也完全一致：

| case | bf16 max_ulp | fp32 max_ulp |
|---|---|---|
| orig U(-3,3) | 0 | 4908 |
| normal(0,1) | 1 | 16315 |
| near0 1e-8..1e-2 | 13061 | 8.56e8 |

结论：SIMT 只是换了一种表达“谁来做分 lane”的方式，数值语义不变。
它的价值在代码更短、尾段处理自动；代价是放弃对 lane 的显式控制。

特殊值：四条实现（bf16/fp32 × SIMD/SIMT）全部满足
`sinh(NaN)=NaN`、`sinh(+Inf)=+Inf`、`sinh(-Inf)=-Inf`。
padding 路径：`(64, 200)` 的 bf16 输入补到 256 列，输出 shape 不变，`max_ulp = 0`。

---

## 十、误差机制小结

| 机制 | 触发条件 | 表现 | 对策 |
|---|---|---|---|
| 公式上溢窗口 | `88.72 < \|x\| < 89.41`（fp16：11.09~11.78） | `inf`，但真值有限 | `e^(x−ln2)` 把阈值推到 89.41 |
| 结果上溢 | `\|x\| > 89.41` | 正确结果就是 `inf` | 非有限值单独判，不参与算术比较 |
| 近零抵消 | `\|x\|` 很小 | 绝对误差 ~1e-7，ULP 上万 | 近零走 Taylor 分支 |
| 输出量化 | bf16 只有 7 位显式尾数 | 量化误差 | golden 按输出 dtype 舍入 |
| 固定阈值失效 | `inf − inf = NaN`；近零相对误差无界 | 正确结果被判失败 / 错误被放行 | ULP + 非有限值 + 分布覆盖 |

---

## 十一、把样例变成作业

1. **消掉上溢窗口**：把公式改成 `sinh(x) = e^(x−ln2) − e^(−x−ln2)`，
   验证窗口从 88.72 移到 89.41；解释为什么不能再往后推。
2. **近零 Taylor 分支**：当 `|x| < 2^-7` 时直接算 `x + x³/6`，
   重跑近零用例，看 ULP 从 13061 降到多少；解释阈值怎么选。
3. **写对验收**：给出一版判据，使得 `x = 100`（双方都是 inf）判 pass，
   而窗口内的 `x = 88.8` 判 fail。
4. **fp32 的 ULP**：解释为什么 bf16 输出是 0 ULP、fp32 输出却有 4908~16315 ULP；
   构造一组输入让两者的差距最大。
5. **SIMT 参数**：把 `threads` 从 512 改成 128 / 1024，确认数值不变，
   并观察 `T.Parallel` 如何切分列。
6. **通用形状**：去掉 2D 限制，把 `(M, N)` 推广到任意 N（含非 128 倍数），
   比较 padding、mask、尾块三种方案。
7. **工程化**：参照 `/home/y00936642/ops-tilelang` 的组织方式
   （`xxx.py` 对外接口 + `xxx_kernel.py` 计算核 + `tests/`），
   把本样例拆成同样结构。

---

## 十二、延伸阅读

- `examples/ascend/example_vecadd.py` —— 同一份代码里同时给出 SIMD 和 SIMT 两种写法；
- `examples/ascend/example_rmsnorm.py` —— 逐元素 + 归约的组合；
- `/home/y00936642/ops-tilelang/src/cann_ops_tilelang/` —— 工业级算子仓：
  `attention/rope_kernel.py`、`sampling/prompt_logprobs_kernel.py` 等都有 `T.SimtVF` 的真实用法；
- `tilelang/language/tir/op.py` —— `T.sinh` 只是 CUDA 后端的通用 intrinsic，
  Ascend 后端没有对应模板，所以本题必须手写 exp 公式；
- `docs/programming_guides/language_basics.md` —— `T.Parallel`、`T.copy` 的语义；
- IEEE 754 / bf16 舍入规则 —— 理解 ULP 和“正确舍入”的出发点。
