# Tanh 精度实战：从 AscendC 到 TileLang

> 一个 fp16 tanh 算子，四种算法路径，一组真值测试。
> 主题不是“跑多快”，而是：**同一份公式，在不同精度下会错成什么样；以及 1e-3 的验收为什么挡不住它。**

> **来源**：原始 AscendC 工程 `/home/y00936642/TanhCustom`；本目录的 `tanh_tilelang.py`
> 是它的 TileLang 移植，`test_tanh_accuracy.py` 是配套精度测试。
> 实测环境：Ascend 950DT（`Ascend950DT_9574`）、CANN 9.3.0、torch_npu 2.10.0、
> tilelang 0.1.16+git37d66396。

---

## 一、为什么拿 tanh 讲精度

tanh 是 GELU、注意力门控、各种 gating 里最常见的饱和函数。它有两个特点，使它成为
“精度测试”的天然样本：

1. **值域有界、动态范围大**。输出永远在 `(-1, 1)`，但输入从 `1e-8` 到 `1e4` 都可能出现；
2. **公式里有 exp 和减法**。fp16 的指数范围只有 `±65504`，`exp(x)` 在 `x > 11.09` 就溢出；
   分子 `e^x − e^-x` 在 `|x|` 很小时又是两个接近的数相减，会抵消。

用一句话概括这个算子：**输入范围决定了公式能不能用，输出精度决定了验收怎么写**。

原始算子的契约很明确（`op_host/tanh_custom.cpp`）：

| 项 | 值 |
|---|---|
| 输入 | `x`, fp16, ND |
| 输出 | `y`, fp16, 与输入同 shape |
| 计算精度 | 内部升 fp32 |
| 平台 | ascend910b / ascend950 |

---

## 二、原始 AscendC 实现拆解

### 2.1 Tiling

`op_host/tanh_custom.cpp` 固定 `BLOCK_DIM = 8`、`TILE_NUM = 8`，把总长度按核数均分：

```cpp
this->blockLength = totalLength / AscendC::GetBlockNum();
this->tileNum = tileNum;
this->tileLength = this->blockLength / tileNum / BUFFER_NUM;   // BUFFER_NUM = 2
```

每个核负责 `blockLength` 个元素，再切成 `tileNum × 2` 份，双缓冲流水搬运。
原始测试形状是 `[8, 2048] = 16384` 个元素，于是每核 2048 个，每个 buffer 只有 128 个。

### 2.2 计算

`op_kernel/tanh_custom.cpp` 的核心只有几行：

```cpp
// tanh(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
Cast(xF, xLocal, CAST_NONE, tileLength);      // fp16 -> fp32
Exp(ePos, xF, tileLength);                    // e^x
Muls(xF, xF, -1.0f, tileLength);              // -x
Exp(eNeg, xF, tileLength);                    // e^-x
Add(xF, ePos, eNeg, tileLength);              // 分母
Sub(ePos, ePos, eNeg, tileLength);            // 分子
Div(ePos, ePos, xF, tileLength);              // fp32 结果
Cast(yLocal, ePos, CAST_RINT, tileLength);    // fp32 -> fp16，就近舍入
```

代码里有一条很关键的注释：

> tanh 的计算在 fp32 下进行，保证 fp16 输入下的精度（fp16 直接做 exp 差分会因抵消损失精度）

这一步是对的：fp16 直接算确实不行。但它只解决了一半问题——**升到 fp32 之后，exp 仍然会溢出**，
只是阈值从 11.09 推到了 88.72。而原始测试分布是 `U(-3, 3)`，永远碰不到这条边界。

---

## 三、移植到 TileLang

### 3.1 结构映射

| AscendC | TileLang | 说明 |
|---|---|---|
| `SetBlockDim(8)` | `T.Kernel(8)` | 每个 AI Core 一个 block |
| `TQue` + `BUFFER_NUM=2` | `T.annotate_buffer_versions({x: 2, y: 2})` | 输入/输出各开两份缓冲 |
| `T.Pipelined` 不在原工程里 | `T.Pipelined(iterations, num_stages=2)` | 搬运与计算重叠 |
| `DataCopy` | `T.copy` | 整块搬运 |
| `Cast` | `T.Cast` | 实测按就近舍入（对应 `CAST_RINT`） |
| `Exp/Add/Sub/Div/Muls` | `T.exp` 等 | 逐元素向量指令 |
| `__aicore__` 手写线程 | `T.SimtVF(threads=512)` + `T.Parallel` | 线程绑定交给编译器 |

核心 kernel（节选自 `tanh_tilelang.py`）：

```python
with T.Kernel(num_blocks) as bx:
    x = T.alloc_shared((tile,), FP16)
    xf = T.alloc_shared((tile,), FP32)
    yf = T.alloc_shared((tile,), FP32)
    y = T.alloc_shared((tile,), FP16)
    T.annotate_buffer_versions({x: num_stages, y: num_stages})

    for step in T.Pipelined(iterations, num_stages=num_stages):
        begin = (step * num_blocks + bx) * tile
        T.copy(X[begin : begin + tile], x)

        with T.SimtVF(threads=threads):
            for i in T.Parallel(tile):
                xf[i] = T.Cast(FP32, x[i])
            ...
            for i in T.Parallel(tile):
                y[i] = T.Cast(FP16, yf[i])

        T.copy(y, Y[begin : begin + tile])
```

默认参数保持和原工程同构：`num_blocks=8`、`tile=2048`、`num_stages=2`。
tile 内再做 512 线程的并行，`2048 / 512 = 4` 个元素/线程。

### 3.2 主机侧：任意长度

kernel 要求长度是 `num_blocks × tile = 16384` 的整数倍。`tanh()` 包装函数把任意长度
padding 到这个粒度，跑完再切回来：

```python
padded_n = (n + granule - 1) // granule * granule
padded = torch.zeros(padded_n, ...)   # tanh(0)=0，0 padding 不污染有效输出
padded[:n] = flat
out = compiled(padded)[:n].reshape(shape)
```

这也是一个值得讲的点：**补零只对“0 是单位元”的逐元素算子成立**，换成 `exp`、`rsqrt`
这类算子就不能这么写。

### 3.3 四种计算路径

`tanh_tilelang.py` 用一个 `mode` 参数保留四条路线，方便同台对比：

| mode | 中间精度 | 公式 | 用途 |
|---|---|---|---|
| `fp16` | fp16 | `(e^x−e^-x)/(e^x+e^-x)` | 反例：不升精度 |
| `exp32` | fp32 | 同上 | 忠实移植原 AscendC 实现 |
| `stable` | fp32 | `sign(x)·(1−e^-2\|x\|)/(1+e^-2\|x\|)` | 无溢出修复 |
| `intrinsic` | fp32 | `T.tanh(x)` | 硬件指令，推荐 |

四条路径的接口完全一致，精度差异只来自“中间表示 + 公式”。

---

## 四、四条路径的精度表现

### 4.1 `fp16`：指数范围不够

fp16 的最大有限值是 65504，`exp(x)` 在 `x > ln(65504) ≈ 11.09` 时溢出为 `inf`。
之后 `inf / inf = NaN`，正输入和负输入都会中招。

实测（`U(-100,100)`，65536 个样本）：

```text
NaN 数量：58251（89%）
最大 ULP：252（在未溢出的样本里）
```

这个分布里的 ULP 峰值反而比 `U(-3,3)` 小（252 vs 2950），因为 `U(-100,100)` 里接近 0 的
样本很少，大部分值都饱和到 ±1。近零分布才是 ULP 的重灾区，见下面。

近零处还有另一类问题。`x = 1e-3` 时，`e^x` 和 `e^-x` 都是 `≈1` 的数，相减只剩两位有效数字。
实测近零分布 `1e-8 ~ 1e-2` 上最大误差 **3072 ULP**，而绝对误差只有 `2.8e-4`。

### 4.2 `exp32`：忠实移植，但 |x| > 88.7 仍然溢出

fp32 的最大值约 `3.4e38`，`exp(x)` 的溢出阈值是 `ln(3.4e38) ≈ 88.72`。
超过之后，`inf/inf` 一样是 NaN：

```text
U(-100,100)：   7392 个 NaN（11.28%，正好是 |x|>88.7 的占比）
logmag 1e-4..1e4：16893 个 NaN
U(-3,3)：       0 个 NaN
```

**这就是原算子的真实风险**：它只在 `U(-3,3)` 上测过，而那正好是公式完全安全的区间。
把输入换成 `U(-100,100)`，同一个公式会直接输出 NaN。

需要说明：我们无法在这里重新运行原始的 AscendC 工程，所以“AscendC 的 Exp 在 |x|>88.7 时
是否是同样的溢出语义”属于推断；但我们在 TileLang 上用同一公式、同一 fp32 精度复现了
NaN 结果。建议在原始工程里补一条大值用例确认。

### 4.3 `stable`：把指数压到 (0, 1]

```text
tanh(x) = sign(x) · (1 − e^(−2|x|)) / (1 + e^(−2|x|))
```

`e^(−2|x|)` 永远不超过 1，不存在上溢；`x = ±inf` 时指数是 0，结果是 ±1；`x = NaN` 时结果
仍是 NaN。代价是近零处仍有 `1 − e^(−2|x|)` 的抵消，但 fp32 的绝对误差只有 `~1e-7`，
对 fp16 输出来说足够。

实测：全部分布无非有限值错误，`max_ulp ≤ 1`。

### 4.4 `intrinsic`：交给硬件

`T.tanh` 在本机映射为硬件 tanh。实测在全部有限样本上与“fp64 真值正确舍入到 fp16”
**0 ULP 偏差**（`0-ULP 占比 100%`），特殊值语义也正确：

```text
tanh(NaN) = NaN
tanh(+inf) = +1，tanh(-inf) = -1
```

为什么 `stable` 偶尔是 1 ULP 而 `intrinsic` 是 0？`stable` 先在 fp32 里算出结果，再舍入到
fp16，这叫**双重舍入**：fp32 结果恰好落在两个 fp16 数中间时，可能舍到错误的一侧。
`intrinsic` 由硬件直接给出 tanh 结果，实测没有出现这个问题。1 ULP 的差异不是错误，
是浮点实现自由度的正常范围；验收时写 `≤ 1 ULP` 比写 `== 0 ULP` 更稳妥。

---

## 五、误差机制小结

| 机制 | 触发条件 | 表现 | 对策 |
|---|---|---|---|
| 指数上溢 | fp16: `\|x\|>11.09`；fp32: `\|x\|>88.72` | `inf/inf = NaN` | 换稳定式或用硬件 tanh |
| 近零抵消 | `\|x\|` 很小，`e^x − e^-x` | 绝对误差小、ULP 误差大 | 升 fp32 + 硬件 tanh |
| 双重舍入 | fp32 结果再转 fp16 | 偶发 1 ULP | 验收用 `≤1 ULP` |
| 输出量化 | fp16 只有 10 位尾数 | 半 ULP 的固有误差 | 不能当作实现缺陷 |

---

## 六、golden 怎么造：不要拿被测公式当真值

原始工程的 `AclNNInvocation/scripts/gen_data.py`：

```python
def tanh(x):
    return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))

input_x = np.random.uniform(-3, 3, [8, 2048]).astype(np.float16)
golden = tanh(input_x)
```

问题有两层：

1. **公式与被测实现完全相同**。实现里的 bug，golden 里也有，测试永远发现不了；
2. **中间结果按 fp16 存储**。`np.exp` 对 float16 数组返回 float16，每一步都已经量化。

实测这个 golden 自己有多准（同一份 `U(-3,3)`，对照 CPU fp64）：

```text
fp16 golden vs fp64：max_abs = 1.064e-03，max_ulp = 2950，0-ULP 占比 39.9%
```

而工程里遗留的那次运行产物显示，原算子的输出其实**比 golden 准得多**：

```text
AscendC output vs fp64：max_abs = 2.441e-04，max_ulp = 1，0-ULP 占比 99.99%
output vs golden：      max_abs = 9.766e-04（约 1 个 fp16 ULP）
```

也就是说：**golden 才是误差更大的那一方**，但 1e-3 的验收让两边都“通过”了。
更极端的是大值域：`np.exp` 在 fp16 上 `x > 11.09` 就得到 `inf`，golden 直接是 NaN：

```text
x = ±11.1, ±12 → golden = [nan, nan, nan, nan]
```

正确的做法：

- 在 CPU 上用 **fp64** 算真值：`torch.tanh(x.double())`；
- 如果算子输出是 fp16，比较对象是“真值**正确舍入**到 fp16”的结果；
- NaN/Inf 单独判定，不要混进常规误差统计。

---

## 七、验收口径：1e-3 能挡住什么

原始 `verify_result.py` 的逻辑是：

```text
atol 通过： |y − golden| <= 1e-3
rtol 通过： |y − golden| / (max(|y|, |golden|) + 1e-3) <= 1e-3
整体通过： 两个条件里至少一个的失败比例 <= 0.1%
```

它的问题不在“1e-3 这个数”，而在**误差度量的形状**：

1. **在 |y|≈1 附近，1e-3 约等于 1 个 fp16 ULP**（`[1,2)` 的 ULP 是 `2^-10 ≈ 9.77e-4`），
   所以这一段的判定还算合理；
2. **在 |y| 很小时，atol 完全主导**。`x = 1e-3` 时 `tanh(x) ≈ 1e-3`，允许 `1e-3` 的绝对误差
   等于允许 100% 的相对误差；
3. **它不检查 NaN/Inf**。NaN 参与比较一律为 False，会被算成“失败”；反过来，如果 golden
   也是 NaN（比如 fp16 公式生成的大值 golden），两边 NaN 也会让脚本直接判失败。

这正是 `fp16` 路径能“通过”的原因：在 `U(-3,3)` 上它的最大绝对误差 `1.064e-3` 只比 1e-3
略大，但 rtol 的分母加了 1e-3，失败比例仍在 0.1% 以内；而它的真实 ULP 误差是 **2950**。

推荐的验收组合（本目录的测试就是这么做的）：

| 维度 | 判据 | 说明 |
|---|---|---|
| 有限值精度 | `max_ulp <= 1`（对照正确舍入的 fp16） | 能抓住近零抵消、双重舍入 |
| 相对误差 | `\|y−ref\| / max(\|y\|,\|ref\|) <= 1e-3` | 大值域 |
| 非有限值 | NaN/Inf 与真值**逐元素一致** | 防止溢出被 atol 掩盖 |
| 分布覆盖 | 原始分布 + 大值 + 近零 + 边界 | 见下一节 |

---

## 八、测试设计

`test_tanh_accuracy.py` 的用例：

| 用例 | 目的 |
|---|---|
| `orig U(-3,3)` | 复现原始工程分布，证明“原测试能过” |
| `U(-1,1)`、`normal(0,1)` | 常规分布 |
| `logmag 1e-4..1e4` | 对数均匀，同时覆盖很小和很大的输入 |
| `U(-100,100)` | 跨越 fp32 exp 的 88.7 阈值 |
| `near0 1e-8..1e-2` | 近零抵消 |
| `edges` | `0、±0、1e-8、±1、±10、±11、±20、±80、±88、±89、±100、±1000、±65504` |
| 特殊值 | `NaN → NaN`、`±Inf → ±1`（单独判定） |
| padding 路径 | `n = 20000`，验证非整除长度与 shape 保持 |

ULP 误差用位模式算，而不是用 `(y−ref)/ulp` 估：

```python
def ordered_keys(bits):
    bits = bits.astype(np.uint16)
    sign = (bits & 0x8000).astype(bool)
    mag = bits & 0x7FFF
    return np.where(sign, 0x8000 - mag, 0x8000 + mag).astype(np.int32)

ulp = np.abs(ordered_keys(y.view(np.uint16)) - ordered_keys(ref16.view(np.uint16)))
```

把 fp16 的位模式映射成单调整数后，两个值的键差就是 ULP 距离；`±0` 映射到同一个键，
NaN/Inf 单独过滤。

测试里还有一条**反向断言**：错误的实现必须按预期失败。比如

- `exp32` 在 `U(-100,100)` 上必须出现 NaN；
- `fp16` 在 `U(-3,3)` 上必须出现上百 ULP 的误差。

否则说明测试本身失效了。这比只断言“好实现能过”更能防止测试退化。

---

## 九、实测结果

环境：Ascend 950DT、CANN 9.3.0、torch_npu 2.10.0、tilelang 0.1.16+git37d66396。
每个用例 65536 个 fp16 样本，真值为 CPU fp64 `torch.tanh`。
`max_abs` 只在有限样本上统计；`原验收` 指按 `verify_result.py` 的逻辑判定。

| case | mode | max_abs | max_ulp | 0-ULP 占比 | 非有限值不符 | 原验收 | NaN 数 |
|------|------|---------|---------|------------|--------------|--------|--------|
| orig U(-3,3) | fp16 | 1.064e-03 | 2950 | 39.9% | 0 | pass | 0 |
| orig U(-3,3) | exp32 | 2.441e-04 | 1 | 100.0% | 0 | pass | 0 |
| orig U(-3,3) | stable | 2.441e-04 | 1 | 100.0% | 0 | pass | 0 |
| orig U(-3,3) | intrinsic | 2.441e-04 | 0 | 100.0% | 0 | pass | 0 |
| U(-1,1) | fp16 | 8.826e-04 | 3061 | 43.7% | 0 | pass | 0 |
| U(-1,1) | exp32 | 2.440e-04 | 1 | 100.0% | 0 | pass | 0 |
| U(-1,1) | stable | 2.440e-04 | 1 | 100.0% | 0 | pass | 0 |
| U(-1,1) | intrinsic | 2.440e-04 | 0 | 100.0% | 0 | pass | 0 |
| normal(0,1) | fp16 | 1.064e-03 | 3034 | 42.6% | 0 | pass | 0 |
| normal(0,1) | exp32 | 2.441e-04 | 1 | 100.0% | 0 | pass | 0 |
| normal(0,1) | stable | 2.441e-04 | 1 | 100.0% | 0 | pass | 0 |
| normal(0,1) | intrinsic | 2.441e-04 | 0 | 100.0% | 0 | pass | 0 |
| logmag 1e-4..1e4 | fp16 | 1.064e-03 | 3072 | 21.9% | 24301 | FAIL | 24301 |
| logmag 1e-4..1e4 | exp32 | 2.441e-04 | 1 | 99.2% | 16893 | FAIL | 16893 |
| logmag 1e-4..1e4 | stable | 2.441e-04 | 1 | 100.0% | 0 | pass | 0 |
| logmag 1e-4..1e4 | intrinsic | 2.441e-04 | 0 | 100.0% | 0 | pass | 0 |
| U(-100,100) | fp16 | 9.871e-04 | 252 | 73.4% | 58251 | FAIL | 58251 |
| U(-100,100) | exp32 | 2.441e-04 | 0 | 100.0% | 7392 | FAIL | 7392 |
| U(-100,100) | stable | 2.441e-04 | 0 | 100.0% | 0 | pass | 0 |
| U(-100,100) | intrinsic | 2.441e-04 | 0 | 100.0% | 0 | pass | 0 |
| near0 1e-8..1e-2 | fp16 | 2.826e-04 | 3072 | 7.9% | 0 | pass | 0 |
| near0 1e-8..1e-2 | exp32 | 3.328e-07 | 1 | 67.3% | 0 | pass | 0 |
| near0 1e-8..1e-2 | stable | 3.328e-07 | 0 | 100.0% | 0 | pass | 0 |
| near0 1e-8..1e-2 | intrinsic | 3.328e-07 | 0 | 100.0% | 0 | pass | 0 |
| edges | fp16 | 6.129e-04 | 1678 | 57.1% | 32762 | FAIL | 32762 |
| edges | exp32 | 1.246e-04 | 0 | 100.0% | 18720 | FAIL | 18720 |
| edges | stable | 1.246e-04 | 0 | 100.0% | 0 | pass | 0 |
| edges | intrinsic | 1.246e-04 | 0 | 100.0% | 0 | pass | 0 |

三个可以直接读出来的结论：

1. **`fp16` 在常规分布上就能骗过 1e-3 验收**：`U(-3,3)` 上 max_ULP 2950，`原验收` 仍是 pass；
2. **`exp32` 的失败只由输入域决定**：`U(-3,3)` 全对，`U(-100,100)` 直接 11.28% NaN；
3. **`stable` / `intrinsic` 在所有分布上 `非有限值不符 = 0`，`max_ulp <= 1`**。

补充结果：

```text
特殊值：tanh(NaN)=NaN True，tanh(+inf)=+1 且 tanh(-inf)=-1 True
padding：n=20000（padding 到 32768），max_ulp=0，shape 保持 True
```

---

## 十、移植保真度：与原始 AscendC 产物逐位对比

原工程目录里留有一次运行的 `input/input_x.bin`、`output/golden.bin`、`output/output_z.bin`
（16384 个 fp16）。我们直接拿同一份输入跑 TileLang 移植：

```text
exp32    vs AscendC output：max_abs = 0.0       完全一致 100.0%
intrinsic vs AscendC output：max_abs = 3.05e-05  完全一致 99.99%
```

`exp32` 模式与原 AscendC 输出**逐位相同**。这说明：

- 移植没有改变数值语义；
- 前面关于原实现的误差分析（fp64 golden、ULP）可以放心地套到原算子上；
- 原算子在 `U(-3,3)` 上的精度确实很好（max_ulp = 1），问题只在输入域覆盖。

---

## 十一、结论与练习

### 结论

1. **fp16 算子必须升 fp32 算，但升 fp32 不等于安全**：还要检查输入域是否会让 exp 溢出。
2. **公式选择决定定义域**：`(e^x−e^-x)/(e^x+e^-x)` 在 fp32 下也有 88.7 的硬边界；
   稳定式和硬件 `T.tanh` 没有这个限制。
3. **golden 必须独立于被测实现**：fp16 公式 golden 自己就有 2950 ULP 的误差，
   用它做基准等于让实现自己考自己。
4. **1e-3 的验收挡不住近零误差和非有限值**，要补 ULP 和非有限值判据。
5. **测试分布就是测试的边界**：`U(-3,3)` 上的全绿，不代表 `U(-100,100)` 也能跑。

### 练习

1. **bf16 版本**：把输入输出换成 bf16，重复同一张表。bf16 只有 8 位尾数，`[0.5,1)` 的
   ULP 是 `2^-9 ≈ 1.95e-3`，`1e-3` 的 atol 已经小于 1 ULP。原有的验收口径还成立吗？
2. **去掉 padding**：用显式 mask 处理非整除长度，与补零方案对比精度和代码复杂度。
   注意对 tanh 来说补 0 是合法的，换成 `exp` 就不合法了。
3. **无 tanh 指令的后端**：把 `intrinsic` 分支替换成 `stable`，确认全范围仍然 `≤1 ULP`，
   并解释近零处为什么不会超过 1 ULP。
4. **补一条能抓住溢出的用例**：往原工程的测试数据里加 `|x| > 89` 的样本，重跑
   `verify_result.py`，观察它从 pass 变成 fail，并说明原因。
5. **双重舍入实验**：构造一组输入，使 `exp32` 与 `intrinsic` 的结果相差 1 ULP，
   用 fp64 判断哪一边才是正确舍入。
6. **重新构建并实测原 AscendC 算子**：在 `TanhCustom` 里把 `gen_data.py` 的分布改成
   `U(-100,100)`，确认原实现在大值上的真实行为（是 NaN 还是饱和），补上本节的推断缺口。

---

## 十二、延伸阅读

- `/home/y00936642/TanhCustom/TanhCustom/op_kernel/tanh_custom.cpp` —— 原始 AscendC 实现；
- `/home/y00936642/TanhCustom/AclNNInvocation/scripts/gen_data.py`、`verify_result.py`
  —— 原始 golden 与验收逻辑；
- `tilelang` 仓库 `examples/ascend/example_vecadd.py` —— 本移植的流水/双缓冲模板；
- `tilelang` 仓库 `examples/ascend/example_rmsnorm.py` —— 同类逐元素/归约算子的写法；
- `docs/programming_guides/language_basics.md` —— `T.Parallel`、`T.copy` 的语义；
- IEEE 754 / fp16 舍入规则：理解 ULP、双重舍入和正确舍入的出发点。
