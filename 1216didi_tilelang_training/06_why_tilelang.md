# 06 为什么选 TileLang：从同一个 Add 算子看三种语言

> 本章回答两个问题：
> 1. 同一个 Add，AscendC / Triton / TileLang 各要写多少代码、控制到什么程度？
> 2. DeepSeek 为什么在 AscendC 和 Triton 之外，选择 TileLang？

## 0. 一句话

**AscendC 是"把硬件摊开给你"的 C++ DSL；Triton 是"把 GPU 抽象好给你"的 Python DSL；
TileLang 是"把 tile、搬运、流水摊开，但用 Python 写"的中间层。**

DeepSeek 选 TileLang，不是因为它比 AscendC 更底层，也不是因为它比 Triton 更易用，
而是因为它在 **控制力 / 生产力 / 硬件覆盖** 三者之间取了平衡：

- 能显式控制 UB/L1、DMA、流水、layout、SIMD/SIMT；
- 能用 Python 快速迭代、autotune、看生成代码；
- 一套 DSL 覆盖 NVIDIA GPU 和 Ascend NPU。

---

## 1. 同一个 Add：三种写法

任务：`C[i] = A[i] + B[i]`，fp32，长度 N 是 `tile` 的整数倍，且
`N % (tile × cores) == 0`。为了公平，三种写法都只做"向量加"，
不引入融合、量化等额外逻辑。

### 1.1 AscendC（C++，Ascend 专用）

AscendC 的 device kernel 核心是 `TPipe` + `TQue` + `GlobalTensor` + `LocalTensor`，
搬运和计算要自己排队：

`cann/ops-math/examples/add_example/op_kernel/add_example.h:29`（节选）

```cpp
template <typename T>
class AddExample {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                const AddExampleTilingData* tilingData) {
        blockLength_ = ...;                 // 本核处理多少元素
        ubLength_    = tilingData->ubFactor; // 每次搬多少
        int64_t blockOffset = tilingData->blockFactor * AscendC::GetBlockIdx();
        inputGMX.SetGlobalBuffer((__gm__ T*)x + blockOffset, blockLength_);
        inputGMY.SetGlobalBuffer((__gm__ T*)y + blockOffset, blockLength_);
        outputGMZ.SetGlobalBuffer((__gm__ T*)z + blockOffset, blockLength_);
        pipe.InitBuffer(inputQueueX, 2, ubLength_ * sizeof(T));  // 双缓冲
        pipe.InitBuffer(inputQueueY, 2, ubLength_ * sizeof(T));
        pipe.InitBuffer(outputQueueZ, 2, ubLength_ * sizeof(T));
    }

    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum) {
        LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
        LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
        DataCopyParams p{1, currentNum * sizeof(T), 0, 0};
        DataCopyPad(xLocal, inputGMX[progress * ubLength_], p, {false, 0, 0, 0});
        DataCopyPad(yLocal, inputGMY[progress * ubLength_], p, {false, 0, 0, 0});
        inputQueueX.EnQue(xLocal);
        inputQueueY.EnQue(yLocal);
    }

    __aicore__ inline void Compute(int64_t currentNum) {
        LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
        LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
        LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
        Add(zLocal, xLocal, yLocal, currentNum);   // 计算
        outputQueueZ.EnQue<T>(zLocal);
        inputQueueX.FreeTensor(xLocal);
        inputQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN,  2> inputQueueX;
    TQue<QuePosition::VECIN,  2> inputQueueY;
    TQue<QuePosition::VECOUT, 2> outputQueueZ;
    GlobalTensor<T> inputGMX, inputGMY, outputGMZ;
};
```

这还只是 device 侧的一个类。一个可交付的 AscendC 自定义算子还要：

- kernel 入口 `add_example.cpp`（38 行，含 tiling key 分派）；
- host tiling `add_example_tiling.cpp`（158 行，算 blockFactor/ubFactor、校验 shape/dtype）；
- op def `add_example_def.cpp`（54 行，注册输入输出和 tiling）；
- infershape `add_example_infershape.cpp`（47 行）；
- CMake、op graph、测试等。

仓内这个 Add 样例的核心 5 个文件合计 **约 420 行**（不含 CMake/测试）。
如果只算 device kernel class，约 125 行。

**特点**：

- 控制力最强：每条 `DataCopyPad`、`EnQue/DeQue`、队列深度都是你写的；
- 但 C++、厂商绑定、host/device 两套代码，迭代慢；
- 双缓冲要靠 `TQue` 深度和手工排布，没有高层流水抽象。

### 1.2 Triton（Python，GPU）

Triton 的 Add 非常短，tiling、线程映射、shared memory 都由编译器管：

```python
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)


def add(x, y):
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    add_kernel[grid](x, y, out, n, BLOCK=1024)
    return out
```

**特点**：

- 约 20 行，GPU 上生产力极高；
- 抽象是"program/block + `tl.load/tl.store` + mask"，没有显式的 UB/L1、DMA 队列、
  多缓冲或 pipe 级同步；
- 主线面向 NVIDIA/AMD GPU；Ascend 侧有 `triton-ascend` 等生态路线，
  但与 CUDA 主线的成熟度/算子覆盖不同，不能把这段代码直接当 Ascend 实现。

### 1.3 TileLang（Python，Ascend 950）

TileLang 的 Add 比 Triton 多不了几行，但 tile、UB、流水、版本数都是显式的：

```python
import tilelang
import tilelang.ascend.language as T


@tilelang.jit(out_idx=[-1])
def add(N, tile=8192, cores=64, stages=2):
    @T.prim_func
    def main(A: T.Tensor((N,), "float32"),
             B: T.Tensor((N,), "float32"),
             C: T.Tensor((N,), "float32")):
        with T.Kernel(cores) as core:
            a = T.alloc_shared((tile,), "float32")   # UB
            b = T.alloc_shared((tile,), "float32")
            c = T.alloc_shared((tile,), "float32")
            T.annotate_buffer_versions({a: stages, b: stages, c: stages})

            for step in T.Pipelined(N // (tile * cores), num_stages=stages):
                base = (step * cores + core) * tile
                T.copy(A[base:base + tile], a)       # GM -> UB，显式
                T.copy(B[base:base + tile], b)
                with T.SimtVF(threads=2048):
                    for i in T.Parallel(tile):
                        c[i] = a[i] + b[i]
                T.copy(c, C[base:base + tile])       # UB -> GM，显式

    return main
```

- `T.alloc_shared` 就是 UB，`T.copy` 就是 MTE2/MTE3 搬运；
- `T.Pipelined(..., num_stages=2)` + `annotate_buffer_versions` 显式开多缓冲；
- `T.SimtVF` / `T.Parallel` 是高层向量写法；需要时把计算区换成显式 SIMD：

```python
with T.SimdVF():
    mask = T.simd.pset(32)                      # 64 个 fp32 lane
    for i in range(tile // 64):
        a_reg = T.simd.vld(a[i * 64])
        b_reg = T.simd.vld(b[i * 64])
        T.simd.vsts(c[i * 64], T.simd.vadd(a_reg, b_reg, mask), mask)
```

**特点**：

- 约 20–30 行，接近 Triton 的生产力；
- 但 tile、UB、DMA、流水深度、buffer 版本都在代码里，能像 AscendC 一样控制；
- 需要时能下探到 `T.simd.*` 指令级；不需要时用 `T.Parallel` 保持简洁；
- 同一套 tile 级写法有 CUDA/HIP/Ascend 后端（Ascend 950 用主仓 `ascend`，
  A2/A3 用 `tilelang-ascend` / `tilelang-mlir-ascend`）。

### 1.4 代码量对比

| 实现 | 语言 | 作者要写的核心代码 | 控制力 | 硬件覆盖 |
|---|---|---:|---|---|
| AscendC | C++ | **约 420 行 / 5 个文件**（device kernel 约 125 行） | 最高（Ascend） | 仅 Ascend |
| Triton | Python | **约 20 行** | 中（GPU 抽象内） | NVIDIA/AMD 为主 |
| TileLang | Python | **约 20–30 行** | 高（可下探 intrinsic） | CUDA/HIP/Ascend |

> 行数不是唯一指标。AscendC 的 420 行里，host tiling/op def/infershape 是
> 生产级自定义算子必须的；Triton/TileLang 把这些交给编译器/运行时。
> 这张表想说明的是：**TileLang 用接近 Triton 的代码量，拿到了接近 AscendC 的控制力。**

---

## 2. "中间选择"到底中间在哪

常见说法是"TileLang 是 AscendC 和 Triton 的中间选择"。更准确地说，它在三个轴上
各取了一段：

| 轴 | AscendC | Triton | TileLang |
|---|---|---|---|
| **控制力** | 最高：pipe/queue/DMA/同步全手写 | 中：block 抽象，编译器管内存 | 高：显式 tile/UB/L1/流水/intrinsic |
| **生产力** | 低：C++、host/device 两套 | 高：Python、~20 行 | 高：Python、~20–30 行 |
| **硬件覆盖** | 仅 Ascend | NVIDIA/AMD 为主 | CUDA/HIP/Ascend 950/A2/A3 |

所以"中间"不是简单的"抽象层高低"，而是：

> **在需要控制的地方（搬运、流水、片上内存、向量指令）给你控制；
> 在不需要的地方（同步、tiling 展开、代码生成）帮你自动化；
> 同时不把你锁死在一个硬件厂商上。**

这三条里，第三条对 DeepSeek 尤其重要。

---

## 3. 为什么 DeepSeek 选 TileLang

> 下面区分"公开事实"和"工程推断"。公开事实来自 TileLang 仓里的 DeepSeek
> 示例与 release notes；推断部分是基于 DeepSeek 的负载和硬件约束的分析。

### 3.1 负载需要显式控制，不是普通 GEMM

DeepSeek 的核心算子是 MLA（head dim 576/512）、稀疏注意力、MoE、FP8/FP4 量化、
采样等，很多是**访存受限 + 不规则**的。

这类算子要打到接近 roofline，必须控制：

- 哪些数据进 UB/L1/寄存器，什么时候搬；
- 搬多大、几级流水、几个 buffer 版本；
- Cube 和 Vector 怎么分工、怎么同步；
- 融合后中间结果留在哪一层。

Triton 的 block 抽象对这些控制不够细；AscendC 够细但写起来慢。
TileLang 的 `T.copy` / `T.Pipelined` / `T.Persistent` /
`annotate_buffer_versions` / `T.SimdVF` 正好落在这个区间。

### 3.2 有直接的性能证据：MLA 约 80 行，对齐 FlashMLA

TileLang 的 DeepSeek MLA 示例写得很明确：

- TileLang 实现**约 80 行 Python**；
- 性能与手写 CUTLASS 的 FlashMLA **相当**；
- **明显超过 FlashInfer 和 Triton**；
- V3.2 的 sparse MLA pipelined 版本按 FlashMLA 的调度手工编排，
  在 H800 上接近 **600 TFLOPs**。

对 DeepSeek 来说，这就是"用低得多的代码量，拿到接近手写 CUDA 的性能"。
如果 Triton 已经够用，就没有必要引入一个新 DSL；MLA 这个案例至少说明，
在 DeepSeek 最在意的算子上，Triton 没有达到 TileLang 的性能/可控性水平。

### 3.3 一套 DSL 同时覆盖 NVIDIA 和 Ascend

这是最关键、也最容易被忽略的一条：

- AscendC 只能写 Ascend；
- Triton 主线是 NVIDIA/AMD GPU，Ascend 侧是另一条生态线；
- TileLang 主仓支持 CUDA/HIP/Ascend 950；A2/A3 走
  `tilelang-ascend` / `tilelang-mlir-ascend`。

从 DeepSeek 在两类平台上的算子投入、以及 TileLang 同时维护 950 和 A2/A3 后端
来看，跨后端复用是明确诉求：**同一套 tile 级代码/调优经验可以跨后端复用**。
`examples/deepseek_v4` 在 TileLang 主仓和 `tilelang-ascend` 里都有对应实现，
就是这条路的体现。

### 3.4 开放、可改、可 upstream

TileLang 基于 TVM，编译器开源，DeepSeek 可以：

- 加 intrinsic / pass / 调度策略；
- 针对 MLA、sparse attention、top-k 等改代码生成；
- 把优化回馈上游（V3.2 sparse MLA backward、top-k 1.9× 提升、
  V4 operators 等都在 TileLang 的 release notes 里）。

Triton 也开源，但抽象和 pass 体系是 GPU-centric；AscendC 则是厂商主导。
对要长期深度定制 kernel 的团队，TileLang 的可控性更合适。

### 3.5 Python 生产力 + autotune + 可读生成代码

DeepSeek 的算子变体很多（不同 head dim、稀疏度、量化格式、batch 形状），需要快速迭代：

- Python 写法的开发迭代通常比 C++/AscendC 快一个量级（经验值）；
- TileLang 有 autotune、`get_kernel_source()` 可看生成代码、msprof/nsys 可接；
- 出问题能定位到具体 tile/流水/同步，而不是黑盒。

### 3.6 不是排他选择

DeepSeek 并没有放弃 CUDA/CUTLASS：

- FlashMLA 仍是 CUTLASS/CUDA 手写；
- DeepGEMM 是 CUDA 库；
- TileLang 更多承担"快速开发、跨后端、可定制"的角色。

所以更准确的说法是：

> **DeepSeek 在"需要手写极致性能"的地方继续用 CUDA/CUTLASS，
> 在"需要快速迭代 + 跨 NVIDIA/Ascend"的地方用 TileLang；
> Triton 在 MLA 基准上落后于 TileLang（可控性差距是工程推断）；
> AscendC 则被限制在 Ascend 单平台。**

---

## 4. 什么时候不该选 TileLang

选型要讲边界，否则培训会变成布道：

| 场景 | 更合适的选择 | 原因 |
|---|---|---|
| 只做 Ascend、追求最后 5% 性能 | AscendC | 控制力最强，厂商工具链最完整 |
| 只做 NVIDIA、团队已深度使用 Triton | Triton | 生态/调试/人才最成熟，常见算子够用 |
| NVIDIA 极致性能、CUTLASS 已有最佳实现 | CUDA/CUTLASS | 手写模板仍是上限 |
| 需要 CUDA + Ascend 一套代码、且要控制搬运/流水 | **TileLang** | 多后端 + 显式 tile 级控制 |
| 需要快速试很多 tile/量化/稀疏变体 | **TileLang** | Python + autotune + 可读生成代码 |

TileLang 的代价也要讲清楚：

- 比 Triton 年轻，API 和编译器仍在快速演进；
- 遇到编译器 bug 时，需要能看 IR/生成代码，团队要有一定编译器能力；
- 社区和第三方库不如 Triton/CUDA 大；
- 不是所有算子都能自动达到 CUTLASS/AscendC 的上限，需要手调。

---

## 5. 培训讲法：一页纸

如果只留一页 PPT：

> **同一个 Add：**
> AscendC 约 420 行（C++、host/device 两套、仅 Ascend）；
> Triton 约 20 行（Python、GPU 抽象、Ascend 需另走生态）；
> TileLang 约 20–30 行（Python、显式 UB/流水、可下探 SIMD、覆盖 Ascend/NVIDIA）。
>
> **DeepSeek 选 TileLang：**
> 不是因为它比 AscendC 更底层，也不是因为它比 Triton 更易用，
> 而是因为它在"能控制内存/流水/指令"和"能快速写、跨 NVIDIA/Ascend 复用"
> 之间取得了平衡。MLA 用约 80 行 Python 达到 FlashMLA 同级性能，是最直接的证据。

---

## 6. 代码来源

| 内容 | 路径 |
|---|---|
| AscendC Add 样例 | `cann/ops-math/examples/add_example/`（`op_kernel/add_example.h`、`op_host/add_example_tiling.cpp` 等） |
| Triton Add | Triton 官方 vector-add 教程的等价最小写法 |
| TileLang Ascend Add | `tilelang/examples/ascend/example_vecadd.py`（完整可跑版，含 benchmark） |
| TileLang CUDA Add | `tilelang/examples/elementwise/example_elementwise_add.py` |
| DeepSeek MLA 示例与性能说明 | `tilelang/examples/deepseek_mla/README.md` |
| DeepSeek V3.2 稀疏 MLA | `tilelang/examples/deepseek_v32/README.md` |
| DeepSeek V4 / mHC 示例 | `tilelang/examples/deepseek_v4/`、`examples/deepseek_mhc/` |
| A2/A3 的 DeepSeek V4 示例 | `tilelang-ascend/examples/deepseek_v4/` |
