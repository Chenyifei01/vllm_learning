# Sinh 算子精度实验文档

| 项 | 内容 |
|---|---|
| 实验名称 | 基于 TileLang 的 Ascend Sinh 算子实现与精度分析 |
| 实验对象 | `sinh(x) = (e^x − e^(-x)) / 2` |
| 基础篇 | 2D、bf16、显式 SIMD 指令（`T.SimdVF` + `T.simd.*`） |
| 进阶篇 | fp32 + SIMD、bf16/fp32 + SIMT（`T.SimtVF` + `T.Parallel`） |
| 关注点 | 数值精度与验收方法，**不涉及性能** |
| 参考实现 | `sinh_simd_2d.py` / `sinh_advanced.py` |
| 验收脚本 | `test_sinh_accuracy.py`（退出码 0 为通过） |

---

## 一、实验目的

1. 掌握 Ascend 向量编程的两个层次：显式 SIMD 指令与 SIMT 线程模型；
2. 理解 2048-bit 向量寄存器、lane 数、mask、`vcvt` 的 `part` 分段；
3. 能够为双曲函数建立正确的误差模型：上溢窗口、近零抵消、特殊值；
4. 学会写一套能区分“实现错误”和“验收错误”的精度测试。

---

## 二、实验对象：Sinh 算子

### 2.1 数学公式

双曲正弦的定义：

```text
sinh(x) = (e^x − e^(-x)) / 2
```

本实验实现的就是这个公式的直接求值，不使用任何近似多项式。另有等价形式：

```text
sinh(x) = (e^x)(1 − e^(-2x)) / 2
sinh(x) = e^(x − ln2) − e^(−x − ln2)
```

后两种形式在实验后两节的上溢分析中会用到。

### 2.2 功能与规格

| 项 | 规格 |
|---|---|
| 功能 | 对输入张量逐元素求双曲正弦 |
| 输入 `X` | 2D，形状 `(M, N)`，行主序连续存储，位于 NPU 上 |
| 输出 `Y` | 形状 `(M, N)`，dtype 与 `X` 相同 |
| 基础篇 dtype | `bfloat16` |
| 进阶篇 dtype | `float32`（SIMD / SIMT），以及 SIMT 下的 `bfloat16` |
| 元素语义 | `Y[i, j] = sinh(X[i, j])`，元素间互不依赖 |
| 边界要求 | 基础篇列数可任意；内部按 128 列对齐补零后切回原形状 |

算子本身是纯逐元素映射，没有归约、没有跨元素依赖，因此：

- 不需要同步原语，`T.SimdVF` 内各 lane 独立；
- 每行可以独立分配给一个 AI Core（本实验 `T.Kernel(rows)`）；
- 输出与输入可以共用同一块 UB 区域，但参考实现保持分离以便阅读。

### 2.3 数学性质

| 性质 | 表达式 | 对实现的意义 |
|---|---|---|
| 奇函数 | `sinh(−x) = −sinh(x)` | 可只实现半边；也意味着符号错误会成对出现 |
| 单调递增 | `d/dx sinh(x) = cosh(x) > 0` | 可用单调位模式键做 ULP 距离 |
| 值域 | `(−∞, +∞)` | 输出**可能上溢**，不同于 tanh |
| 小量展开 | `sinh(x) = x + x³/6 + O(x⁵)` | `|x| → 0` 时可用多项式绕开抵消 |
| 大量展开 | `sinh(x) ≈ e^x / 2` | `|x|` 大时结果由 `e^x` 决定 |
| 零点 | `sinh(0) = 0` | 补零不会污染有效输出；−0 的符号会丢失（见 2.4） |

### 2.4 特殊值与边界

| 输入 | IEEE 754 期望 | 本公式行为 | 是否一致 |
|---|---|---|---|
| `NaN` | `NaN` | `e^NaN` 传播为 `NaN` | 是 |
| `+Inf` | `+Inf` | `inf − 0 = inf` | 是 |
| `-Inf` | `-Inf` | `0 − inf = -inf` | 是 |
| `+0` | `+0` | `1 − 1 = +0` | 是 |
| `-0` | `-0` | `1 − 1 = +0` | **否，符号丢失** |

`-0` 是本公式唯一不满足 IEEE 语义的输入：`e^(-0) = e^(+0) = 1`，相减得到 `+0`。
实测 `sinh_simd(-0)` 输出位模式为 `0x0000`，即 `+0`。
注意 ULP 位模式键把 `+0` 和 `-0` 映射到同一个键，所以 ULP 指标**看不到**这个问题，
只有逐位比较或 `signbit` 检查能发现。

### 2.5 上溢窗口

设输出 dtype 的最大有限值为 `Fmax`：

| dtype | `Fmax` | `e^x` 上溢点 `ln(Fmax)` | `sinh(x)` 上溢点 `ln(2·Fmax)` |
|---|---|---|---|
| fp16 | 65504 | 11.09 | 11.78 |
| fp32 / bf16 | 3.4028e38 | 88.72 | 89.41 |

由此产生三种区间：

```text
        |x| < 88.72          公式与真值都有限，正常计算
 88.72 < |x| < 89.41          公式里的 e^x 已溢出，但 sinh(x) 可表示  ← 错误窗口
        |x| > 89.41           真值本身溢出，正确输出就是 inf
```

错误窗口内实现输出 `inf`、真值有限，是公式的结构性误差；
而 `|x| > 89.41` 时输出 `inf` 是**正确**的，验收必须接受。

---

## 三、实验环境与文件

### 3.1 环境

| 项 | 实测值 |
|---|---|
| NPU | Ascend 950DT（`Ascend950DT_9574`） |
| CANN | 9.3.0 |
| torch_npu | 2.10.0 |
| tilelang | 0.1.16+git37d66396 |

运行前确认 `import torch_npu` 与 `import tilelang.ascend.language` 成功。

### 3.2 文件

| 文件 | 作用 |
|---|---|
| `sinh_simd_2d.py` | 基础篇参考实现，入口 `sinh_simd(x)` |
| `sinh_advanced.py` | 进阶篇，入口 `sinh_simd_fp32(x)`、`sinh_simt(x, dtype, threads)` |
| `test_sinh_accuracy.py` | 精度套件，四条实现 × 七种分布 + 特殊值 + padding |
| `Sinh精度实战教程.md` | 原理讲解与实测表 |
| 本文档 | 实验手册：算子定义、API 定义、操作步骤、报告要求 |

---

## 四、实验内容

### 4.1 基础篇（必做）

实现 `sinh_simd(x)`：

- 输入输出均为 `(M, N)` 的 bf16 张量；
- 使用 `T.Kernel(M)`，一行一个 AI Core；
- 使用 `T.SimdVF` + 显式指令完成计算；
- 列数任意：不是 128 的整数倍时，主机侧补零到 128 的倍数，算完切回原形状。

关键约束：

1. **必须先在 fp32 中计算**。CANN 9.3 的 `asc_exp`/`asc_neg` 没有 bf16 重载，
   直接在 bf16 寄存器上调用 `vexp` 会编译失败；
2. 一个 bf16 寄存器是 128 lane，升宽后变成两个 64 lane 的 fp32 寄存器；
3. 窄化回 bf16 时用 `part=0/1` 分别写两半，再用 `vadd` 拼成一个 128 lane 寄存器。

### 4.2 进阶篇（选做）

1. **fp32 + SIMD**：去掉升宽/窄化，每轮处理 64 个元素；
2. **SIMT**：用 `T.SimtVF(threads=512)` + `T.Parallel(cols)` 表达同一计算，
   由编译器把迭代分给线程。

---

## 五、需要使用的 API 及其定义

以下签名与语义均取自本仓源码，路径相对 tilelang 仓库根目录。

### 5.1 总览

| 分类 | API | 一句话作用 |
|---|---|---|
| 程序结构 | `T.prim_func`、`T.Tensor` | 声明 kernel 与张量参数 |
| 启动 | `T.Kernel` | 1-D AI Core 网格 |
| 内存 | `T.alloc_shared` | 分配 UB 缓冲区 |
| 搬运 | `T.copy` | GM ↔ UB 数据搬运 |
| 循环 | `T.serial` | 串行循环 |
| SIMD 区域 | `T.SimdVF` | 寄存器级 SIMD 作用域 |
| SIMD 谓词 | `T.simd.pset` | 生成 lane 掩码 |
| SIMD 访存 | `T.simd.vld`、`T.simd.vsts` | 向量装载 / 存储 |
| SIMD 转换 | `T.simd.vcvt` | 升宽 / 窄化 / 舍入 |
| SIMD 运算 | `T.simd.vexp`、`T.simd.vneg`、`T.simd.vsub`、`T.simd.vadd`、`T.simd.vmuls` | 逐元素数学 |
| SIMT 区域 | `T.SimtVF` | 线程级作用域 |
| SIMT 循环 | `T.Parallel` | 把迭代空间映射到线程 |
| 标量运算 | `T.Cast`、`T.exp` | SIMT 路径的标量公式 |
| 编译 | `tilelang.compile(..., out_idx=-1)` | 编译成可调用 kernel |

### 5.2 程序结构与内存

#### `T.prim_func`

```python
@T.prim_func
def main(X: T.Tensor((rows, cols), DTYPE), Y: T.Tensor((rows, cols), DTYPE)):
    ...
```

装饰器，把 Python 函数转换为 TIR `PrimFunc`。函数体在装饰时被记录成 IR，
因此循环边界、形状都必须是编译期常量（本实验用 `lru_cache` 按形状缓存编译结果）。

#### `T.Tensor(shape, dtype)`

张量参数的缓冲区类型注解。`shape` 为静态形状元组，`dtype` 为元素类型字符串
（`"bfloat16"`、`"float32"`）。标注后的参数在 kernel 内按缓冲区访问，如 `X[bx, 0:cols]`。

#### `T.Kernel`

```python
def Kernel(*blocks, prelude=None) -> KernelLaunchFrame
```

Ascend 方言的启动接口（`tilelang/ascend/language/kernel.py:138`）。

| 参数 | 含义 |
|---|---|
| `*blocks` | 1-D 网格长度，即 AI Core 数；只允许一个维度 |
| `prelude` | 注入到生成代码前的 AscendC 源码，本实验不用 |

`with T.Kernel(rows) as bx:` 中 `bx` 是 core 索引（`blockIdx.x`）。
与 CUDA 版不同，这里**没有 `threads=` 参数**：线程域必须由 kernel 体内的
`T.SimtVF` 或 `T.SimdVF` 显式声明。

#### `T.alloc_shared`

```python
def alloc_shared(shape, dtype, scope="shared.dyn") -> Buffer
```

分配 Ascend UB（Unified Buffer）上的缓冲区（`tilelang/ascend/language/allocate.py:16`）。
返回 `Buffer`，可像数组一样索引，也可作为 `T.copy`、`vld`/`vsts` 的地址来源。
本实验分配整行的输入、输出各一块。

#### `T.copy`

```python
def copy(src, dst, *, pad_value=None, data_select=False, ...) -> PrimExpr | Stmt
```

区域搬运（`tilelang/ascend/language/copy_op.py:230`）。本实验使用其最基本形式：

```python
T.copy(X[bx, 0:cols], x)   # GM 第 bx 行 → UB
T.copy(y, Y[bx, 0:cols])   # UB → GM 第 bx 行
```

GM↔UB 方向由 Ascend 后端降低为 DMA。源和目标是整块区域，
元素数量必须一致；本实验两侧形状相同。

#### `T.serial`

```python
def serial(start, stop=None, step=None, *, annotations=None) -> ForFrame
```

串行循环（`tilelang/language/loop.py:190`）。与 `T.unroll` 不同，它在运行时循环，
不会把循环体展开复制。**本实验必须用 `T.serial`**：bf16 每个 chunk 要占用若干
向量寄存器，展开 16 个 chunk 会触发
`total stack object size (8032) exceeded vf stack size (6144)`。

### 5.3 SIMD 区域与指令

#### `T.SimdVF`

```python
def SimdVF(latency=0, lanes=128) -> SimdVFFrame
```

构造寄存器级 SIMD 作用域（`tilelang/ascend/language/frame.py:182`）。
`with T.SimdVF():` 内的 `T.simd.*` 调用会直接降低为 CCE 向量指令。

| 参数 | 含义 |
|---|---|
| `latency` | 调度器使用的延迟（周期），0 表示用默认模型；本实验用默认 |
| `lanes` | PTO SIMD 路径的逻辑 lane 数，取 64/128/256；AscendC 降低时忽略该参数，保持物理 2048-bit 寄存器宽度 |

物理寄存器宽度与 lane 数的关系：

| 元素宽度 | lane 数 |
|---|---|
| 8 bit | 256 |
| 16 bit（bf16/fp16） | **128** |
| 32 bit（fp32/int32） | **64** |

#### `T.simd.pset`

```python
def pset(elem_width: int, dist: str = "PAT_ALL")
```

生成谓词掩码（`tilelang/ascend/language/simd.py:111`），返回 `boolx256`。

| 参数 | 含义 |
|---|---|
| `elem_width` | 谓词粒度：8/16/32/64 位元素 |
| `dist` | lane 分布模式，`"PAT_ALL"` 表示全 lane 有效 |

本实验建两个掩码：`m16 = T.simd.pset(16)`（bf16 用）、`m32 = T.simd.pset(32)`（fp32 用），
并把它们显式传给每条指令。若不传，`mask=None` 会按被操作向量的元素宽度
自动取全 lane 掩码（同一作用域内复用）。

#### `T.simd.vld`

```python
def vld(addr, dist="NORM", *, post_inc=None)
```

向量装载（`simd.py:324`）。从 UB 地址 `addr` 连续装入一个满寄存器，
返回该元素类型 × lane 数的向量值。

| 参数 | 含义 |
|---|---|
| `addr` | `BufferLoad`（如 `x[c * 128]`）或已包装的 `access_ptr` |
| `dist` | 数据分布，普通连续装载为 `"NORM"` |
| `post_inc` | 后自增指针模式，本实验不用 |

对 bf16 缓冲区，`T.simd.vld(x[c * 128])` 返回 `bfloat16x128`；
对 fp32 缓冲区，`T.simd.vld(x[c * 64])` 返回 `float32x64`。
访问范围由编译器按 lane 数自动包装为 `access_ptr`。

#### `T.simd.vsts`

```python
def vsts(addr, src, mask=None, dist="NORM_B32", extent=None)
```

向量存储（`simd.py:457`）：把寄存器 `src` 写入 UB 地址 `addr`。

| 参数 | 含义 |
|---|---|
| `mask` | 只写掩码为真的 lane；`None` 时按 `src` 的 dtype 取全 lane 掩码 |
| `dist` | 存储分布，满寄存器连续存储用默认值即可 |
| `extent` | 覆盖默认访问跨度，本实验不用 |

本实验中的两次 bf16 半寄存器合并后，用
`T.simd.vsts(y[c * 128], merged, m16)` 一次写回 128 lane。

#### `T.simd.vcvt`

```python
def vcvt(src, target_dtype, mask=None, round="ROUND_R", sat=True, part=0,
         mode="MODE_ZEROING")
```

向量类型转换（`simd.py:1227`）。

| 参数 | 含义 |
|---|---|
| `target_dtype` | 目标元素类型：`"float32"`、`"bfloat16"`、`"float16"`、`"int32"` 等 |
| `round` | 舍入模式，默认 `"ROUND_R"`（就近舍入、偶数优先） |
| `sat` | 溢出时是否饱和到目标范围；升宽时该参数无意义 |
| `part` | 半寄存器 / 四分之一寄存器选择：`0`=`PART_EVEN`（低半），`1`=`PART_ODD`（高半） |
| `mode` | 未写 lane 的处理：`"MODE_ZEROING"`（默认，置 0）或 `"MODE_MERGING"`（保留旧值） |

本实验的两个方向：

```python
lo = T.simd.vcvt(v, "float32", m16, part=0)   # 128×bf16 的低 64 个 → 64×fp32
hi = T.simd.vcvt(v, "float32", m16, part=1)   # 高 64 个 → 64×fp32

y_lo = T.simd.vcvt(out_lo, "bfloat16", m32, part=0)  # 低半写回，高半按 MODE_ZEROING 置 0
y_hi = T.simd.vcvt(out_hi, "bfloat16", m32, part=1)  # 高半写回，低半为 0
merged = T.simd.vadd(y_lo, y_hi, m16)                # 0 + x 拼回 128 lane
```

`MODE_ZEROING` 是合并技巧成立的前提：两半互不覆盖，另一半必为 0。

#### `T.simd.vexp`

```python
def vexp(src, mask=None, mode="MODE_ZEROING", precision=None)
```

逐元素自然指数 `e^x`（`simd.py:878`），返回与 `src` 同 dtype/lane 的向量。

| 参数 | 含义 |
|---|---|
| `precision` | 精度选择：`"ftz_true"`（裸硬件 SFU）、`"ftz_false"`（1 ULP 精度路径）；精确路径仅支持 fp32 |

本实验 `precision=None`，使用硬件默认实现。注意 **bf16 没有重载**，
`T.simd.vexp` 必须作用在 fp32（或 fp16）向量上。

#### `T.simd.vneg`

```python
def vneg(src, mask=None, mode="MODE_ZEROING")
```

逐元素取负（`simd.py:905`）。本实验用于构造 `e^(-x)`：`vexp(vneg(x))`。
同样没有 bf16 重载，所以在 fp32 上进行。

#### `T.simd.vsub` / `T.simd.vadd`

```python
def vsub(src0, src1, mask=None, mode="MODE_ZEROING")
def vadd(src0, src1, mask=None, mode="MODE_ZEROING")
```

逐元素减 / 加（`simd.py:641` / `simd.py:572`）。两个操作数必须同 dtype。

- `vsub`：`out = e^x − e^(-x)`；
- `vadd`：只用于把两个 bf16 半寄存器拼成 128 lane（0 + x = x）。

#### `T.simd.vmuls`

```python
def vmuls(src, scalar, mask=None, mode="MODE_ZEROING")
```

向量乘标量（`simd.py:1480`）。本实验用 `vmuls(diff, 0.5, m32)` 实现除以 2。
与 `vdiv` 相比没有特殊值陷阱（`0/2` 与 `×0.5` 都正确），也避开了除法精度问题。

### 5.4 SIMT 区域与标量运算

#### `T.SimtVF`

```python
def SimtVF(threads=128, latency=0) -> SimtVFFrame
```

线程级作用域（`tilelang/ascend/language/frame.py:107`）。

| 参数 | 含义 |
|---|---|
| `threads` | 线程数，可以是 `int` 或最多 3 维的 `list/tuple`；缺省维度补 1 |
| `latency` | 调度延迟，0 用默认模型 |

`with T.SimtVF(threads=512):` 之后，`T.get_thread_binding()` 返回本作用域的线程变量，
`T.Parallel` 的迭代空间会映射到这些线程上。作用域结束后自动恢复外层上下文。

#### `T.Parallel`

```python
def Parallel(*extents, coalesced_width=None, loop_layout=None, annotations=None) -> ForFrame
```

并行循环（`tilelang/language/loop.py:13`）。在 `T.SimtVF` 内，它把迭代空间
切分给线程执行。

| 参数 | 含义 |
|---|---|
| `*extents` | 迭代范围，可多维 |
| `coalesced_width` | 合并访存宽度提示 |
| `loop_layout` | 显式指定迭代到线程的映射（`T.Fragment`） |

当迭代数不是线程数的整数倍时，尾段由谓词化处理，**不需要主机侧补零**。
实测 `(16, 200)`、`threads=512` 时输出与正确舍入逐位一致。

#### `T.Cast`

```python
T.Cast(dtype, value)
```

TIR 标量类型转换（`tilelang/language/tir/ir.py` 中的 `cast`）。SIMT 路径上：

```python
xf = T.Cast("float32", x[i])                 # 读 bf16，升 fp32
y[i] = T.Cast(dtype, result)                 # 结果窄化回输出 dtype
```

按 IEEE 就近偶数舍入，与 `vcvt` 的 `ROUND_R` 一致。

#### `T.exp`

```python
T.exp(x)
```

TIR 自然指数 intrinsic。在 SIMT 作用域内编译为硬件 exp 调用，输入输出同 dtype；
本实验先 `T.Cast` 到 fp32 再求值。它和 `T.sinh` 不同：`T.sinh` 只有 CUDA 模板，
Ascend 后端不可用，这正是本题要手写公式的原因。

### 5.5 编译与调用

```python
kernel = tilelang.compile(sinh_simd_kernel(rows, cols), out_idx=-1)
y = kernel(x)
```

| 参数 | 含义 |
|---|---|
| `out_idx=-1` | 把最后一个张量参数作为返回值分配并返回 |

kernel 的形状是静态的，所以主机侧按 `(rows, padded_cols)` 做 `lru_cache`；
不同形状会触发一次新的编译。

---

## 六、API 与参考代码对照

基础篇核心 20 行与 API 的对应关系：

| 代码 | API | 说明 |
|---|---|---|
| `with T.Kernel(rows) as bx:` | `T.Kernel` | 一行一个 core |
| `x = T.alloc_shared((cols,), DTYPE)` | `T.alloc_shared` | UB 行缓冲 |
| `T.copy(X[bx, 0:cols], x)` | `T.copy` | GM → UB |
| `with T.SimdVF():` | `T.SimdVF` | 进入寄存器级 SIMD |
| `m16 = T.simd.pset(16)` | `T.simd.pset` | 128 lane 掩码 |
| `v = T.simd.vld(x[c * 128])` | `T.simd.vld` | 装入 128×bf16 |
| `T.simd.vcvt(v, "float32", m16, part=0)` | `T.simd.vcvt` | 低半升 fp32 |
| `T.simd.vexp(lo, m32)` | `T.simd.vexp` | `e^x` |
| `T.simd.vneg(lo, m32)` | `T.simd.vneg` | `−x` |
| `T.simd.vsub(ep, en, m32)` | `T.simd.vsub` | `e^x − e^(-x)` |
| `T.simd.vmuls(d, 0.5, m32)` | `T.simd.vmuls` | `× 0.5` |
| `T.simd.vcvt(out, DTYPE, m32, part=0)` | `T.simd.vcvt` | 窄化低半 |
| `T.simd.vadd(y_lo, y_hi, m16)` | `T.simd.vadd` | 合并两半 |
| `T.simd.vsts(y[c * 128], merged, m16)` | `T.simd.vsts` | 写回 128×bf16 |
| `for c in T.serial(chunks)` | `T.serial` | 运行时循环 |

SIMT 路径：

| 代码 | API |
|---|---|
| `with T.SimtVF(threads=512):` | `T.SimtVF` |
| `for i in T.Parallel(cols):` | `T.Parallel` |
| `T.Cast("float32", x[i])` | `T.Cast` |
| `T.exp(xf)`、`T.exp(-xf)` | `T.exp` |

---

## 七、实验步骤

1. **阅读算子定义**：确认公式、形状、dtype、特殊值（第二、三节）；
2. **运行参考实现**：

   ```bash
   cd sinh算子精度实战
   python sinh_simd_2d.py      # 打印 bit-exact 比例、inf/nan 计数
   python sinh_advanced.py     # fp32 SIMD 与 SIMT 的 bit-exact 比例
   ```

3. **独立实现基础篇**：从空文件写 `sinh_simd_kernel` 与主机包装，
   对照第五节 API 定义；
4. **接入精度套件**：把 `test_sinh_accuracy.py` 的 `VARIANTS` 换成自己的函数，
   运行并记录表 A / 表 B / 表 C；
5. **完成进阶篇**：fp32 SIMD 与 SIMT 各一版，确认 SIMD/SIMT 的 bf16 结果逐位一致；
6. **分析结果**：解释每个 FAIL 的来源（上溢窗口 / 非有限值 / 固定阈值缺陷），
   按第九节写报告。

---

## 八、精度验证方法

### 8.1 golden

```python
ref = torch.sinh(x_in.double()).to(x_in.dtype)
```

两条硬性规则：

1. 用 fp64 真值，不用被测公式自己造 golden；
2. golden 必须舍入到输出 dtype，否则量化误差会被误算成实现误差。

### 8.2 ULP

把浮点位模式映射成单调整数键，键差即 ULP 距离：

```python
b   = bits & 0xFFFF
key = where(sign, 0x8000 - mag, 0x8000 + mag)     # bf16
```

fp32 用 32 位同理。不要用 `|y−ref| / ulp` 估算，因为 ULP 随指数变化。
注意 `+0` 与 `-0` 共享同一个键，符号零问题只能靠逐位比较发现。

### 8.3 判据

| 维度 | 判据 | 目的 |
|---|---|---|
| 有限值精度 | bf16 `max_ulp <= 1`；fp32 报告数值 | 公式误差、抵消 |
| 绝对误差 | 安全区 `max_abs <= 1e-3` | 大量级 |
| 非有限值 | NaN/Inf 与真值逐元素一致 | 上溢、特殊值 |
| 分布覆盖 | 安全区 + 上溢窗口 + 近零 + 边界 | 定义域漏洞 |

固定阈值 `atol=rtol=1e-3 + 0.1% 放行` 不能单独使用，原因有三：

1. `inf − inf = NaN`，双方都是 `inf` 的正确结果会被判失败；
2. 近零处 `1e-3` 的绝对容差等价于 100% 以上相对误差；
3. 绝对误差不随量级缩放，`1e38` 附近 1 个 ULP 就是 `1e31`。

---

## 九、实验报告要求

1. 实现代码（基础篇 + 进阶篇）与运行命令；
2. 表 A（case × variant 的 max_abs / max_ulp / 0-ULP 占比 / 非有限值不符）；
3. 解释以下现象，每条不少于 100 字：
   - bf16 输出在 `U(-3,3)` 上 0 ULP，而 fp32 输出有数千 ULP；
   - 近零用例 `max_abs ≈ 6e-8` 但 `max_ulp` 上万；
   - `edges` 用例固定阈值判 FAIL，但其中大部分差异是正确行为；
   - `-0` 输入得到 `+0` 输出，而 ULP 指标没有报警。
4. 至少一份改进实现及前后对比（任选：`e^(x−ln2)`、
   近零 Taylor 分支、正确的非有限值判据）。

---

## 十、常见错误与排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `no matching function for call to 'asc_exp'` | 在 bf16 寄存器上调用 `vexp`/`vneg` | 先 `vcvt` 到 fp32 |
| `total stack object size exceeded vf stack size` | 用 `T.unroll` 展开了 16 个 chunk | 改 `T.serial` |
| 高位 64 个结果全 0 | 窄化后只写回了一个 `part` | 两个 `part` 都写，再 `vadd` 合并 |
| 输出形状变宽 | 主机侧忘记切回 `out[:, :cols]` | 补零后必须切片并 `contiguous()` |
| golden 看似差 2e-3 | 和未舍入的 fp64 真值比较 | golden 舍入到输出 dtype |
| 测试把正确实现判失败 | 固定阈值无法处理 `inf` | 非有限值单独判类型 |
| 形状不是 128 倍数时结果错位 | 未补零 | 用 `sinh(0)=0` 补零，或改用 SIMT |

---

## 十一、思考题

1. 计算 fp16 输入时 `sinh` 的上溢窗口，并与 fp32/bf16 对照；
2. 把公式改成 `e^(x−ln2) − e^(−x−ln2)`，证明错误窗口右移到 89.41，并解释为何不能再右移；
3. 设计一个近零分支（`|x| < 2^-7` 时用 `x + x³/6`），估计 ULP 改善量；
4. 写一版判据，使 `x = 100`（双方 inf）判 pass、`x = 88.8`（窗口内）判 fail；
5. 解释为什么 `T.SimdVF` 内要用 `T.serial` 而不是 `T.unroll` 遍历 chunk；
6. 把 `threads` 改为 128 / 1024，验证结果不变，并观察 `T.Parallel` 的映射变化；
7. 为 `-0` 输入补一个修复（例如 `vsel` 保留符号），并写对应的位级测试；
8. 把实现推广到任意形状（含非 128 倍数），比较补零、掩码、尾块三种方案。

---

## 十二、参考资料

- `tilelang/ascend/language/simd.py` —— 全部 SIMD 指令的前端定义；
- `tilelang/ascend/language/frame.py` —— `SimdVF` / `SimtVF` 作用域；
- `tilelang/ascend/language/kernel.py` —— Ascend `T.Kernel` 语义；
- `tilelang/ascend/language/copy_op.py`、`allocate.py` —— 搬运与 UB 分配；
- `examples/ascend/example_vecadd.py` —— 同一算子的 SIMD / SIMT 两种写法；
- `examples/ascend/flashmla/quantization.py` —— `vcvt` 的 `part` 分段与 `vadd` 合并实例；
- `tilelang/language/tir/ir.py`、`tilelang/language/tir/op.py` —— `T.exp`、`T.Cast`、`T.sinh` 的 TIR 定义；
- IEEE 754-2019 —— 舍入、ULP、特殊值语义。
