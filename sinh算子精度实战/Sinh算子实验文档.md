# Sinh 算子实验文档（SIMD 实现 + msopprof 采集）

| 项 | 内容 |
|---|---|
| 实验名称 | 基于 TileLang 的 Ascend Sinh 算子实现与性能采集 |
| 算子公式 | `sinh(x) = (e^x − e^(-x)) / 2` |
| 必做内容 | fp32、显式 SIMD 实现（补全 `sinh_exercise.py`） |
| 选做内容 | SIMT 实现与对比（同一文件 `--mode simt`） |
| 拓展内容 | 多缓冲、固定核数 + 多缓冲（两版对照） |
| 性能工具 | `msprof op`（msopprof），`Default,PipeTimeline` |
| 精度验收 | `rtol=1e-5, atol=1e-5`，脚本打印 `PASS` |

---

## 一、实验目的

1. 理解 `sinh` 的数学定义和逐元素计算特点；
2. 掌握 Ascend 上显式 SIMD 的写法：UB 搬运、2048-bit 向量寄存器、lane 划分；
3. 学会用 msopprof 采集算子性能数据，并能读懂、核对、解释这些数据；
4. （选做）用 SIMT 写同一算子，并解释两种写法的性能差异。

---

## 二、算子说明

### 2.1 功能

对输入张量逐元素求双曲正弦：

```text
Y[i, j] = sinh(X[i, j])
```

纯逐元素映射，元素之间没有依赖，因此一个 tile 内部不需要同步，也不需要归约。

### 2.2 公式

```text
sinh(x) = (e^x − e^(-x)) / 2
```

本实验直接按公式求值，不用多项式近似。Ascend 后端没有 `sinh` 硬件指令
（`T.sinh` 只有 CUDA 模板），所以必须手写 `exp` 组合。

等价形式（分析上溢时有用）：

```text
sinh(x) = e^x (1 − e^(-2x)) / 2
sinh(x) = e^(x − ln2) − e^(−x − ln2)
```

### 2.3 实验规格

| 项 | 值 |
|---|---|
| 输入 `X` | `(1024, 1024)`，`float32`，NPU |
| 输出 `Y` | 同形状、同 dtype |
| tile 大小 | `block_M × block_N = 128 × 256` |
| AI Core 数 | `(1024/128) × (1024/256) = 8 × 4 = 32` |
| 每核 UB 用量 | `128 × 256 × 4 B = 128 KiB`（单缓冲、就地计算） |
| 向量寄存器 lane 数 | fp32 每个 2048-bit 寄存器 64 lane |

### 2.4 数值特点（了解即可）

`sinh` 值域无界，直接按公式算有三个坑：

| 现象 | 说明 |
|---|---|
| 上溢窗口 | `e^x` 在 `\|x\| > 88.72` 溢出，但 `sinh(x)` 直到 `89.41` 才溢出；窗口内结果应为有限值 |
| 近零抵消 | `x → 0` 时 `e^x` 与 `e^(-x)` 相减，绝对误差约 `1e-7`，但 ULP 很大 |
| `-0` | `e^(-0) − e^(+0) = 0`，符号丢失，输出 `+0` |

本实验输入是 `torch.randn`，`|x|` 基本在 5 以内，不会触发上溢，正常用
`torch.testing.assert_close(..., rtol=1e-5, atol=1e-5)` 验收即可。
对特殊值和大输入的分析放入思考题。

---

## 三、实验环境与文件

### 3.1 环境

| 项 | 实测值 |
|---|---|
| NPU | Ascend 950DT |
| CANN | 9.3.0 |
| torch_npu | 2.10.0 |
| tilelang | 0.1.16+git37d66396 |

### 3.2 学员文件

本实验只改一个文件：

| 文件 | 作用 |
|---|---|
| `sinh_exercise.py` | 填空练习：TODO 1~3 必做，TODO 4 选做；同一切分、同一套主机验收 |

文件里已经写好切分、`T.copy` 搬运、CCE 打印和 `PASS` 验收，学员只需要把
计算区的三个 `...` 换成正确的 SIMD 表达式；选做再补第四个 `...`，
用 `--mode simt` 运行。

下面的代码片段以 `sinh_exercise.py` 为准；为了讲清结构，偶尔会展开成
与文件等价的完整写法。

---

## 四、必做：显式 SIMD 实现

### 4.1 数据流

一个 kernel、四个步骤：

```text
cid ──> (bx, by) ──> T.copy GM→UB ──> T.SimdVF 逐 lane 计算 ──> T.copy UB→GM
```

1. `T.Kernel(m_num * n_num)` 给出 32 个 core，`cid` 是一维编号；
2. `bx = cid // n_num`、`by = cid % n_num` 把编号还原成 tile 坐标；
3. `T.copy` 把 `128 × 256` 的块搬进 UB；
4. 在 `T.SimdVF()` 里按 64 个 fp32 一组做 `exp/exp/neg/sub/muls`；
5. 结果就地写回同一块 UB，再 `T.copy` 回 GM。

### 4.2 关键点

- **必须显式进入 VF**：Ascend 后端要求逐元素循环位于 `T.SimdVF()`（或
  `T.SimtVF()`）里，否则语义检查报
  `T.Parallel loop ... must be inside a VF block`；
- **一个 fp32 寄存器 64 lane**：`block_N = 256`，所以每行分 `chunks = 4` 次；
- **嵌套循环用 `T.serial`**：保持运行时循环，不在 VF 里展开；
  `T.unroll` 在分段较多时会撑爆 VF 栈（本仓 bf16 版本出现过 8032 > 6144），
  本实验统一用 `T.serial`；
- **就地计算**：单缓冲 128 KiB；如果再开一块同尺寸的 fp32 tile，动态共享内存
  会超过 262144 字节上限，启动时报 `dynamicShareMemSize is invalid`；
- **mask 统一用 `m32`**：`T.simd.pset(32)` 表示 32-bit 元素、全 lane 有效，
  它和 fp32 的 64 lane 是配套的。

### 4.3 待补全代码（必做）

打开 `sinh_exercise.py`，把三个 `...` 换成正确的 SIMD 调用，其余代码不用改。
文件里用 `--mode` 在 SIMD / SIMT 两个分支之间切换，下面只展开 SIMD 分支，
等价于完整文件：

```python
import tilelang
import tilelang.ascend.language as T

LANES_FP32 = 64  # 2048-bit / 32-bit


@tilelang.jit(out_idx=[-1])
def sinh_kernel(M, N, block_M, block_N, dtype="float32"):
    m_num = M // block_M
    n_num = N // block_N
    chunks = block_N // LANES_FP32

    @T.prim_func
    def main(
        X: T.Tensor((M, N), dtype),
        Y: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(m_num * n_num) as cid:
            bx = cid // n_num
            by = cid % n_num

            # 就地计算：单缓冲 128 KiB
            x_ub = T.alloc_shared((block_M, block_N), dtype)

            # 1. 搬入当前 tile
            T.copy(
                X[
                    bx * block_M : (bx + 1) * block_M,
                    by * block_N : (by + 1) * block_N,
                ],
                x_ub,
            )

            # 2. 显式 SIMD：每轮处理 64 个 fp32
            with T.SimdVF():
                m32 = T.simd.pset(32)

                for r in T.serial(block_M):
                    for c in T.serial(chunks):
                        v = T.simd.vld(x_ub[r, c * LANES_FP32])

                        # TODO 1: ep = e^x
                        ep = ...

                        # TODO 2: en = e^(-x)
                        en = ...

                        # TODO 3: out = (ep - en) * 0.5
                        out = ...

                        T.simd.vsts(x_ub[r, c * LANES_FP32], out, m32)

            # 3. 写回
            T.copy(
                x_ub,
                Y[
                    bx * block_M : (bx + 1) * block_M,
                    by * block_N : (by + 1) * block_N,
                ],
            )

    return main


if __name__ == "__main__":
    import torch
    import torch_npu  # noqa: F401

    M, N = 1024, 1024
    block_M, block_N = 128, 256

    kernel = sinh_kernel(M, N, block_M, block_N, dtype="float32")

    # 打印生成的 CCE，确认计算区变成了 simd_inst::* 指令
    print(kernel.get_kernel_source())

    x = torch.randn(M, N, dtype=torch.float32, device="npu")
    y = kernel(x)
    ref = torch.sinh(x)

    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)
    max_abs = (y - ref).abs().max().item()
    print(f"PASS (rtol=1e-5, atol=1e-5): max_abs={max_abs:.3e}")
```

提示：

| TODO | 可用 API | 注意 |
|---|---|---|
| 1 | `T.simd.vexp` | 传 `m32` |
| 2 | `T.simd.vneg` + `T.simd.vexp` | 先取负再求 exp |
| 3 | `T.simd.vsub` + `T.simd.vmuls` | 除以 2 用乘 0.5 |

### 4.4 运行与验收

```bash
cd sinh算子精度实战
python sinh_exercise.py --mode simd
```

先打印 CCE 源码，再打印：

```text
PASS (rtol=1e-5, atol=1e-5): mode=simd shape=(1024, 1024) max_abs=3.815e-06
```

`max_abs` 随每次 `torch.randn` 的输入略有变化，只要 `PASS` 即可。

CCE 里应该能看到 `__simd_vf__` 函数和 `simd_inst::vexp / vneg / vsub / vmuls`，
`main_kernel` 里是 `asc_copy_gm2ub_align → asc_vf_call/直接调用 → asc_copy_ub2gm_align`。

---

## 五、选做：SIMT 实现

### 5.1 与 SIMD 的对应关系

切分、搬运、就地计算都不变，只换计算区：

| 项 | SIMD（必做） | SIMT（选做） |
|---|---|---|
| 作用域 | `T.SimdVF()` | `T.SimtVF(threads=1024)` |
| 迭代表达 | `T.serial` + 手动 64 lane | `T.Parallel(block_M, block_N)` |
| 单元素运算 | `T.simd.vexp/vneg/vsub/vmuls` | `T.exp`、`T.Cast`、四则运算 |
| 生成代码 | `__simd_vf__` + `simd_inst::*` | `__simt_vf__` + `threadIdx.x` + `expf` |
| 性能归属 | `aiv_vec_vf_ratio` | `aiv_vec_simt_vf_ratio` |

### 5.2 待补全代码（选做）

在同一个 `sinh_exercise.py` 里，把计算区切到 SIMT 分支（`--mode simt`），
再补全 TODO 4。切分、搬运、验收与必做部分完全相同：

```python
# 计算区替换成下面这段；其余与必做部分相同
with T.SimtVF(threads=1024):
    for i, j in T.Parallel(block_M, block_N):
        xf = T.Cast("float32", x_ub[i, j])

        # TODO 4: 用标量公式写回
        #         sinh(x) = (exp(x) - exp(-x)) * 0.5
        x_ub[i, j] = ...
```

提示：`T.exp(-xf)` 可以直接写；结果要 `T.Cast(dtype, ...)` 转回 `float32`
（本实验 dtype 就是 fp32，转换可省略，但保留更通用）。

### 5.3 运行与验收

```bash
python sinh_exercise.py --mode simt
```

同样是 `PASS (rtol=1e-5, atol=1e-5)`。生成的 CCE 里是
`__simt_vf__ __launch_bounds__(1024)`，函数体按 `threadIdx.x` 访问 `float2`。

---

## 六、性能采集（msopprof）

### 6.1 采集命令

msopprof 是 `msprof` 的 `op` 子命令，`--kernel-name`、`--aic-metrics`
都是这个子命令的参数：

```bash
cd sinh算子精度实战

# 必做：SIMD
msprof op --output=msprof_simd --kernel-name=main_kernel \
  --aic-metrics=Default,PipeTimeline python sinh_exercise.py --mode simd

# 选做：SIMT
msprof op --output=msprof_simt --kernel-name=main_kernel \
  --aic-metrics=Default,PipeTimeline python sinh_exercise.py --mode simt
```

`msprof op` 后面的 `python …` 整条命令会原样执行，参数可以照常带。
每次采集都会在输出目录下新建一个 `OPPROF_<时间戳>_<随机串>/`，
同一个输出目录采多次时要按时间戳认准最新的一份，不要拿错旧数据。

### 6.2 为什么必须给 `--kernel-name`

进程里除了我们的 kernel，还会下发：

- `torch.randn` 的 `StatelessRandomNormalV3_*`，通常是最先执行的；
- `torch.sinh`、比较、`.item()` 等若干算子。

不给名字，msopprof 会去采进程里第一个匹配的 kernel（通常是 `torch.randn`
下发的 `StatelessRandomNormalV3_*`），日志里也能看到其它 kernel 被标成
`skipped: not selected via --kernel-name`。我们的 kernel 名是 `main_kernel`，
来自生成的 CCE：

```c
extern "C" __global__ __vector__ void main_kernel(__gm__ float* X, __gm__ float* Y)
```

它由 `@T.prim_func def main` 决定，两个文件都叫 `main`，所以都是 `main_kernel`。

### 6.3 输出目录与文件

结果在 `<output>/OPPROF_<时间戳>_<随机串>/` 下：

| 文件 | 内容 |
|---|---|
| `OpBasicInfo.csv` | kernel 名、Task Duration、Block Dim、频率 |
| `PipeUtilization.csv` | 每个 block 的 AIV/pipe 忙时间与占比 |
| `ArithmeticUtilization.csv` | 向量/SIMD-VF/SIMT-VF/SFU 指令占比 |
| `Memory.csv`、`MemoryUB.csv`、`MemoryL0.csv`、`L2Cache.csv` | 各级存储带宽、指令数、命中率 |
| `ResourceConflictRatio.csv` | bank 冲突、等待比例 |
| `trace.json` | SCALAR / MTE2 / VECTOR / MTE3 时间线（MindStudio 可看） |
| `visualize_data.bin` | MindStudio 导入用 |
| `dump/` | 设备侧原始数据（每份约 17 MB，读表时用不到） |

### 6.4 指标怎么读

先看 `OpBasicInfo.csv`：`Task Duration` 是整个算子（32 个 block）的墙钟时间，
`Block Dim` 应为 32。

`PipeUtilization.csv` 每个 block 一行，常用列：

| 列 | 含义 |
|---|---|
| `aiv_time(us)` | 该 core 上 AIV 的总执行时间 |
| `aiv_vec_time(us)` / `aiv_vec_ratio` | vector pipe 忙时间 / 占 `aiv_time` 的比例 |
| `aiv_scalar_time(us)` / `aiv_scalar_ratio` | 标量 pipe 忙时间 / 比例 |
| `aiv_mte2_time(us)` / `aiv_mte2_ratio` | GM→UB 搬运（DMA 入）忙时间 / 比例 |
| `aiv_mte3_time(us)` / `aiv_mte3_ratio` | UB→GM 搬运（DMA 出）忙时间 / 比例 |

注意：各 pipe 是并行工作的，比例是各自忙时间除以 `aiv_time`，**加起来可以超过 100%**，
不代表冲突。看瓶颈要看谁的比例最高。

`ArithmeticUtilization.csv` 里区分两种向量执行模式：

- `aiv_vec_vf_ratio`：SIMD-VF（`T.SimdVF`）占用；
- `aiv_vec_simt_vf_ratio`：SIMT-VF（`T.SimtVF`）占用。

**SIMT 不是没有 vector 时间**，它的计算同样占用 vector pipe，只是计在
`aiv_vec_simt_vf_ratio` 里，而 `aiv_vec_vf_ratio` 为 0；SIMD 版正好相反。

### 6.5 采信前先对账

设备上有别的 NPU 任务时，msopprof 偶发只采到时间线、PMU 计数整组为 0：
`PipeUtilization.csv` 里除 `aiv_time(us)` 外全是 0，`Memory.csv` 的指令数也是 0，
但 `trace.json` 里 VECTOR / MTE2 / MTE3 明明有区间长度。
这种数据 msprof 仍会打印 `All task success`，不能直接填表。

**对账规则**：`PipeUtilization.csv` 的
`aiv_vec_time / aiv_mte2_time / aiv_mte3_time` 应与 `trace.json` 中
VECTOR / MTE2 / MTE3 的区间长度基本一致。对不上就作废重跑；
采集时尽量保证设备上没有其它 NPU 任务。

### 6.6 参考结果

下面是一组参考实测值，用来对照你自己的采集结果；补全后的
`sinh_exercise.py` 与它结构相同，数字应在同一量级，不必逐位相同。
条件：Ascend 950DT，32 个 block，1024×1024 fp32，1650 MHz，背靠背各跑一次
（原始数据见 `perf_data/`）：

| 指标 | SIMD | SIMT |
|---|---|---|
| Task Duration | 7.558 us | 10.153 us |
| AIV time 均值 | 6.000 us | 8.854 us |
| vec 占用 `aiv_vec_ratio` | 21.4% | 38.4% |
| 其中 SIMD-VF `aiv_vec_vf_ratio` | 21.4% | 0 |
| 其中 SIMT-VF `aiv_vec_simt_vf_ratio` | 0 | 38.4% |
| MTE2 占用 | 35.7% | 27.0% |
| MTE3 占用 | 25.6% | 16.5% |
| 标量占用 | 6.6% | 8.1% |

可以观察到的现象：

1. 搬运占比很高（MTE2 + MTE3：SIMD 约 61%，SIMT 约 44%），计算不是唯一瓶颈；
2. SIMD 的 vector 时间只有 1.28 us，SIMT 是 3.40 us——SIMT 的 `float2`
   每线程只做 2 lane，`expf` 也不像 `vexp` 一次 64 lane，单位元素代价更高；
3. 因此 SIMT 版本总时间更长，但它的 vector 占比反而更高。

设备共享时同一窗口内时长有 10% 级抖动；不同采集窗口之间漂移更大——同一份
必做版代码上午采到 7.558 us、中午 6.040 us，差 20%。所以 SIMD / SIMT 只在本表
内横比，不要和别的时间窗口的数据直接算百分比。

### 6.7 采集报告要求

提交你自己采集的一份 SIMD 数据（选做再提交 SIMT），包含：

1. 采集命令、`OPPROF_*` 目录名；
2. `OpBasicInfo.csv` 的 Task Duration、Block Dim；
3. `PipeUtilization.csv` 各 ratio 的均值（多 block 取平均）；
4. 一句话结论：当前瓶颈是计算还是搬运；
5. 对账证据：CSV 的 vec/mte2/mte3 时间与 `trace.json` 对应区间；
6. （选做）SIMD 与 SIMT 的对比：时长、vec 占用、`vec_vf` / `simt_vf` 归属。

均值可以用 pandas 一行算：

```python
import pandas as pd
df = pd.read_csv("msprof_simd/OPPROF_xxx/PipeUtilization.csv")
print(df[["aiv_time(us)", "aiv_vec_ratio", "aiv_mte2_ratio", "aiv_mte3_ratio"]].mean())
```

---

## 七、拓展：多缓冲与固定核数（选学）

必做版有两个结构性问题：

- **搬运与计算串行**：一个 block 内先 GM→UB，再算，再 UB→GM，搬运时
  vector pipe 空转；
- **block 数随 tile 数增长**：`T.Kernel(m_num * n_num)` 在 1024×1024 上是
  32 个 block，4096×4096 就是 512 个；每个 block 都是一次独立的任务下发。

这一节给出两个递进的优化版本，两个都保留，方便对照：

| 文件 | 做的事 |
|---|---|
| `sinh_simd_pipelined.py` | 只做多缓冲，grid 仍是 `m_num × n_num` |
| `sinh_simd_persistent.py` | 固定核数 + 多缓冲，两处一起做 |

### 7.1 优化 A：多缓冲（`sinh_simd_pipelined.py`）

不改变 grid，只把每个 core 的 128×256 整块切成 2 个 64×256 子块，
在子块循环上开流水：

```python
x_ub = T.alloc_shared((sub_M, block_N), dtype)
T.annotate_buffer_versions({x_ub: num_stages})

for s in T.Pipelined(steps, num_stages=num_stages):
    T.copy(X[row0 : row0 + sub_M, col0 : col0 + block_N], x_ub)
    with T.SimdVF(): ...          # 计算，与必做版相同
    T.copy(x_ub, Y[row0 : row0 + sub_M, col0 : col0 + block_N])
```

- `T.Pipelined(steps, num_stages=N)`：把循环体拆成 N 级流水，后端自动插入
  MTE2 / VECTOR / MTE3 之间的事件同步；
- `T.annotate_buffer_versions({x_ub: N})`：给 `x_ub` 分配 N 份，流水相邻阶段
  读写不同副本。

### 7.2 优化 B：固定核数（`sinh_simd_persistent.py`）

grid 固定为设备 AIV 数，每个 core 用 `T.Persistent` 领 tile，多缓冲开在
tile 循环上：

```python
core_num = get_aiv_num()        # Ascend 950DT 上为 56
with T.Kernel(core_num) as cid:
    x_ub = T.alloc_shared((block_M, block_N), dtype)
    T.annotate_buffer_versions({x_ub: num_stages})

    for tile in T.Persistent([num_tiles], core_num, cid, num_stages=num_stages):
        T.copy(X[...], x_ub)          # GM → UB
        with T.SimdVF(): ...          # 计算
        T.copy(x_ub, Y[...])          # UB → GM
```

`get_aiv_num()` 是主机侧查询：`torch_npu.npu.get_device_properties(0).vector_core_num`；
本仓也有等价封装 `tilelang.carver.arch.driver.get_num_vector_cores()`。

```python
def Persistent(domain, wave_size, index, group_size=8, num_stages=0)   # language/loop.py
```

把 `domain`（tile 总数）按 `wave_size` 个 core 分波次：第 `w` 波第 `c` 个 core
领取 `w * wave_size + c` 号 tile，末尾不足一波时用 if 守卫跳过，不会越界。
`num_stages=N` 让第 i 个 tile 计算的同时预取第 i+1 个 tile，并把第 i-1 个
tile 的搬出排在计算之后。

### 7.3 UB 约束

`block_M × block_N × 4 B × num_stages ≤ 248 KiB`（SIMT 上下文另占 32 KiB）。
`128×256` 一份就是 128 KiB，两份 256 KiB 超限，启动时报
`dynamicShareMemSize is invalid`；所以两个版本的 tile 都是 `64×256`，两份
共 128 KiB。`sinh_simd_persistent.py` 对超限参数会直接抛 `ValueError`。

### 7.4 实测对比（同一采集窗口，受控变量）

> 脚本现在默认 `M = N = 4096`，并支持 `--m/--n`；下面 1024×1024 的表是
> 受控实验数据，复现时加 `--m 1024 --n 1024`。2026-12-10 另采了 4096 的
> SIMD / SIMD 多缓冲两份数据（54.936 / 47.192 us，512 个 block，约 9 个
> block/核），见 `perf_data/simd_4096/` 与 `perf_data/simd_pipelined_4096/`；
> 它们与本节 4096 行（56.595 / 48.349 us）不是同一窗口，不要混算。

先说方法：这台设备的绝对时长受状态影响很大——同一份必做版代码，上午采到
7.558 us，中午采到 6.040 us，差 20%。所以下表所有行都在**同一个时间窗口内
重新采集**，只比较行间关系；不同窗口的数据不要直接算百分比。

1024×1024 fp32，1650 MHz，时间单位 us；峰值取最慢 core（关键路径）：

| 编号 | 实现 | block 数 | 核内搬运块 | stages | Task Duration | AIV 峰值 | MTE2 峰值 |
|---|---|---|---|---|---|---|---|
| E0 | 必做版 `sinh_simd.py` | 32 | 128×256 | 1 | 6.040 | 5.459 | 2.180 |
| E1 | 多缓冲 A（`T.Pipelined` 子块） | 32 | 2 × 64×256 | 2 | 4.754 | 4.108 | 2.216 |
| E2 | 固定核数 B，32 核 | 32 | 64×256 | 2 | 4.772 | 4.176 | 2.213 |
| E3 | 固定核数 B，56 核（默认） | 56 | 64×256 | 2 | 4.711 | 4.137 | 2.350 |
| E4 | 固定核数 B，56 核，单缓冲 | 56 | 64×256 | 1 | 6.579 | 5.987 | 2.649 |
| E5 | 固定核数 B，32 核，单缓冲 | 32 | 64×256 | 1 | 6.541 | 5.925 | 2.658 |

每次只改一个变量：

| 对比 | 改变的变量 | 结果 |
|---|---|---|
| E0 → E1 | 加多缓冲（grid、128×256 切分不变） | 6.040 → 4.754，−21% |
| E5 → E2 | 加多缓冲（32 核、64×256 不变） | 6.541 → 4.772，−27% |
| E4 → E3 | 加多缓冲（56 核、64×256 不变） | 6.579 → 4.711，−28% |
| E2 → E3 | 核数 32 → 56（都有多缓冲） | 4.772 → 4.711，≈1%（噪声内） |
| E5 → E4 | 核数 32 → 56（都是单缓冲） | 6.541 → 6.579，≈0 |
| E1 ↔ E2 | 流水实现（同 32 核、同 64×256 搬运块、同 2 版本） | 4.754 vs 4.772，≈0 |
| E0 → E3 | 完整优化组合 | 6.040 → 4.711，−22% |

结论：

1. **多缓冲是唯一稳定、可复现的收益**：三种对照下都是 −21%~−28%，vec 峰值
   基本不变（1.28~1.32），说明省下来的是被 VECTOR 盖住的搬运时间；
2. **固定核数在 1024×1024 上没有收益**：32↔56 核在单缓冲 / 多缓冲下都约等于 0；
   单缓冲 + 64×256 的 E4 / E5 比 E0 还慢 8%，原因见 7.5；
3. **两种流水实现等价**：把核数（32）、搬运块（64×256）、版本数（2）对齐后，
   `T.Pipelined` 子块版与 `T.Persistent` 版只差 0.4%（4.754 vs 4.772），在噪声内。

这也是个方法论提醒：如果拿不同窗口的数据横比，或者一次改两个变量
（比如核数和切分一起变），很容易把设备漂移或核数差异算到"实现更优"头上。
本实验的旧对比就出过这样的偏差：E1 旧数据 5.9~6.6 us、E3 新数据 4.8 us，
看起来差 20% 以上，对齐窗口后其实只差 0.4%。

4096×4096（同一中午窗口，12:08–12:18 采集，组内可比）：

| 配置 | block 数 | Task Duration |
|---|---|---|
| E0 必做版 128×256，单缓冲 | 512 | 56.595 us |
| E1 多缓冲 64×256×2 | 512 | 48.349 us（−15%） |
| B 单开：128×256，stages=1 | 56 | 59.470 us（+5%） |
| E3 固定核数 + 多缓冲 | 56 | 46.001 us（−19%） |

4096 下 tile 数远大于核数，E1 也已经用满 56 个核；E3 比 E1 快 5%
（48.349 → 46.001），主要来自固定核数把 512 次 block 下发压成 56 个常驻
block（也不排除 tile 编号映射带来的细微差异）；1024 下 tile 少，省不到。
两组表相差约 20 分钟，表内横比有效，跨表不要算百分比。

### 7.5 固定核数单独用为什么没有收益

先分清两个因素。把 tile 固定在 128×256、单缓冲，只把 grid 从 32 个 block
换成固定核数的 persistent 循环（同一窗口采集）：

| 配置 | Task Duration | AIV 峰值 |
|---|---|---|
| E0 必做版，32 个 block | 6.040 | 5.459 |
| E7 固定核数，32 核 | 6.179 | 5.482 |
| E6 固定核数，56 核 | 6.396 | 5.823 |

1024×1024 下每个核只有 1 个 tile，persistent 循环体只跑一轮，变化在噪声内
（6.18~6.40 vs 6.04）。E4 / E5 那 6.54 / 6.58 us 里多出来的回退，主要来自
64×256 的小 tile：MTE2 峰值从 2.18 涨到 2.66（DMA 变碎），而单缓冲没有任何
重叠来盖住它。到了 4096×4096，每个核要串行跑 9~10 个 tile，固定核数单开
变成 59.470 vs 56.595（+5%），三个机制才完整暴露：

1. **核内严格串行**：同一块 UB 上，第 i+1 个 tile 的 MTE2 必须等第 i 个
   tile 的 MTE3 完成（WAR 依赖，set/wait flag 卡住），核内没有别的 tile
   可以填补空档；而 block-per-tile 的写法里，block 之间独立，硬件可以把
   前一个 block 的收尾和下一个 block 的启动叠起来；
2. **失去动态负载均衡**：512 个 block 是"谁空谁上"，某个核慢一点不会拖住
   整体；`T.Persistent` 按 wave 静态分配，最慢的核决定结束时间；
3. **循环本身要花标量时间**：每轮索引计算 + 尾块守卫。4096×4096 下每核
   平均标量时间从 0.157 us/block 涨到 0.574 us/tile，计算本来就短，
   这点开销出现在关键路径上。

加上多缓冲后，第 1 条的串行被流水盖住（E5→E2、E4→E3 都降到 4.7 us 左右），
固定核数省下的下发开销才在大规模下变成净收益（4096：48.349 → 46.001，5%）。
所以固定核数要建在多缓冲之上，不能单独用；而 64×256 的小 tile 也只有配上
多缓冲才划算。

### 7.6 动手

1. 分别运行 `python sinh_simd_pipelined.py` 和
   `python sinh_simd_persistent.py`，确认都打印 PASS；
2. 复现 7.4 的受控表：用 `--cores 32/56` 与 `--num-stages 1/2` 组合各采一份
   msprof，注意**同一轮采集要在同一时间段完成**，再和 E0、E1 对比；
3. 解释单缓冲的 E4 / E5 为什么比 E0 还慢；把 `num_stages` 加到 3 需要多少
   UB，当前 tile 是否可行；
4. 用 `--m 4096 --n 4096` 跑 4096×4096，复现 56.595 / 48.349 /
   59.470 / 46.001 us（受控表）或 `perf_data/` 里 12-10 的
   54.936 / 47.192 us，并说明为什么固定核数的收益只在 4096 下显现。

---

## 八、需要使用的 API 及其定义

签名与语义均取自本仓源码（路径相对 tilelang 仓库根目录）。

### 8.1 程序结构与内存

#### `tilelang.jit(out_idx=[-1])`

把 `sinh_kernel(...)` 变成“按参数编译、返回可调用 JITKernel”的函数。
`out_idx=[-1]` 表示最后一个张量参数 `Y` 由运行时负责分配并作为返回值返回，
所以调用形式是 `y = kernel(x)`。

#### `T.prim_func` / `T.Tensor`

```python
@T.prim_func
def main(X: T.Tensor((M, N), dtype), Y: T.Tensor((M, N), dtype)): ...
```

`T.prim_func` 把 Python 函数记录成 TIR `PrimFunc`，函数体在装饰时求值，
因此形状、循环边界必须是编译期常量。`T.Tensor(shape, dtype)` 是张量参数注解。

#### `T.Kernel`

```python
def Kernel(*blocks, prelude=None) -> KernelLaunchFrame   # ascend/language/kernel.py
```

Ascend 方言的启动接口。`*blocks` 只能是 1-D，表示 AI Core 数；
`with T.Kernel(m_num * n_num) as cid:` 里的 `cid` 是 core 编号。
**没有 `threads=` 参数**，线程/lane 由 kernel 内的 VF 作用域声明。

#### `T.alloc_shared`

```python
def alloc_shared(shape, dtype, scope="shared.dyn") -> Buffer   # ascend/language/allocate.py
```

在 UB 上分配缓冲区。返回的 `Buffer` 可以像数组一样索引，也可以作为
`T.copy`、`vld`、`vsts` 的地址来源。本实验只用一块就地缓冲。

#### `T.copy`

```python
def copy(src, dst, *, pad_value=None, ...)   # ascend/language/copy_op.py
```

区域搬运，GM↔UB 方向由后端降低为 DMA：

```python
T.copy(X[bx*block_M:(bx+1)*block_M, by*block_N:(by+1)*block_N], x_ub)  # GM → UB
T.copy(x_ub, Y[...])                                                   # UB → GM
```

#### `T.serial`

```python
def serial(start, stop=None, step=None, *, annotations=None)   # language/loop.py
```

运行时串行循环，不展开循环体。本实验遍历 `block_M` 行和 `chunks` 段。

### 8.2 SIMD 指令

#### `T.SimdVF`

```python
def SimdVF(latency=0, lanes=128)   # ascend/language/frame.py
```

寄存器级 SIMD 作用域。`with T.SimdVF():` 内的 `T.simd.*` 调用直接降低为
CCE 向量指令。Ascend 后端要求逐元素计算必须位于 VF 作用域内。

#### `T.simd.pset`

```python
def pset(elem_width: int, dist="PAT_ALL")   # ascend/language/simd.py
```

生成谓词掩码。`elem_width=32` 对应 fp32（64 lane），`dist="PAT_ALL"` 表示
全 lane 有效。

#### `T.simd.vld` / `T.simd.vsts`

```python
def vld(addr, dist="NORM", *, post_inc=None)
def vsts(addr, src, mask=None, dist="NORM_B32", extent=None)
```

从 UB 地址连续装入一个满寄存器 / 把一个寄存器写回 UB。
fp32 缓冲区上 `T.simd.vld(x_ub[r, c * 64])` 返回 `float32x64`；
写回时显式传 `m32` 保证 64 lane 全部有效。

#### `T.simd.vexp` / `T.simd.vneg`

```python
def vexp(src, mask=None, mode="MODE_ZEROING", precision=None)
def vneg(src, mask=None, mode="MODE_ZEROING")
```

逐元素 `e^x` / 取负，输入输出同 dtype。没有 bf16 重载，本实验用 fp32，
正好匹配。

#### `T.simd.vsub` / `T.simd.vmuls`

```python
def vsub(src0, src1, mask=None, mode="MODE_ZEROING")
def vmuls(src, scalar, mask=None, mode="MODE_ZEROING")
```

逐元素减 / 乘标量。`vmuls(diff, 0.5, m32)` 实现除以 2，避免除法特殊值问题。

### 8.3 SIMT（选做）

#### `T.SimtVF`

```python
def SimtVF(threads=128, latency=0)   # ascend/language/frame.py
```

线程级作用域，`threads` 可以是整数或最多 3 维的 list/tuple。
SimtVF 内部用 `T.Parallel` 表达迭代空间。

#### `T.Parallel`

```python
def Parallel(*extents, coalesced_width=None, loop_layout=None, annotations=None)
```

把多维迭代空间切给线程；迭代数不是线程数整数倍时，尾段自动谓词化。
**必须位于 VF 作用域内**，否则报
`T.Parallel loop ... must be inside a VF block`。

#### `T.Cast` / `T.exp`

```python
T.Cast(dtype, value)
T.exp(x)
```

TIR 标量类型转换 / 自然指数。SIMT 作用域内 `T.exp` 编译为 `expf`；
注意 CANN 9.3 的 `expf` 只能从 `simt_vf` 函数调用，纯标量循环编译不过，
所以必须用 `T.SimtVF` 包住。

### 8.4 查看生成源码

```python
kernel = sinh_kernel(...)
print(kernel.get_kernel_source())   # tilelang/jit/kernel.py
```

`get_kernel_source()` 返回后端的 CCE 源码，SIMD 版是 `__simd_vf__`，
SIMT 版是 `__simt_vf__`，可以对照检查自己的写法。

### 8.5 调试输出：`T.print`

```python
def print(obj=None, msg="")   # ascend/language/print.py
```

- `obj` 可以是 buffer（`local` / `shared` / `shared.dyn` / `global`）、PrimExpr，
  或省略只打一条消息；
- Ascend 上 kernel body 在每个 AI core 上各执行一次，buffer 打印是逐元素
  `printf`，每条都带 `BlockIdx`，所以一般只在一个 block 里打开；
- 打印 UB（`shared.dyn`）buffer 会按 flat index 输出全部元素。练习文件里的
  `--print-ub` 在写回 GM 前打印 0 号 block 的 `x_ub`（128×256 = 32768 行），
  对应代码：

```python
if debug:          # Python 编译期开关，关闭时不会生成打印代码
    if cid == 0:   # 只让 0 号 block 打印
        T.print(x_ub, msg="x_ub before UB->GM")
```

输出形如：

```text
[AIV Block 0/32] msg='x_ub before UB->GM' BlockIdx=0: buffer=x_ub, index=0,
dtype=float32 value=-0.656604
```

`sinh_simd_pipelined.py` 已把这段打印放在 `--print-ub` 后面，默认关闭。
`T.print` 会让 kernel 变慢，采性能时不要打开。

---

## 九、实验步骤

1. **理解算子**：读第二节，确认公式、形状、dtype、数值特点；
2. **读代码结构**：打开 `sinh_exercise.py`，对照第四节看懂切分、`T.copy`
   和 VF 作用域，确认三个 TODO 的位置；
3. **完成填空**：补全三个 TODO，`python sinh_exercise.py --mode simd`
   跑通 `PASS` 并检查 CCE；
4. **采集性能**：按第六节执行 `msprof op`，找到 `OPPROF_*` 目录；
5. **对账并解读**：CSV 与 `trace.json` 对账，填第 6.7 节的表；
6. **选做 SIMT**：补全第五节的 TODO，用 `--mode simt` 跑通并再采一份数据，
   做两版对比；
7. **拓展优化**：按第七节分别运行 `sinh_simd_pipelined.py` 与
   `sinh_simd_persistent.py`，比较多缓冲、固定核数各自的效果；
8. **写报告**：按 6.7 节和第 6.6 节的观察点组织结论。

---

## 十、常见错误与排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `T.Parallel loop ... must be inside a VF block` | 逐元素循环没放进 `T.SimdVF`/`T.SimtVF` | 用 VF 作用域包住 |
| `no matching function for call to 'expf'` | 在 VF 外用标量循环调 `T.exp` | 改用 `T.SimtVF` |
| `dynamicShareMemSize is invalid ... 262144` | UB 超限 | 用单缓冲就地计算，或减小 tile |
| `total stack object size exceeded vf stack size` | 用 `T.unroll` 展开 chunk | 改 `T.serial` |
| 结果只有低 64 个元素对 | 只处理了一个 chunk | `chunks = block_N // 64` 要循环完整 |
| `msprof: unrecognized option` | 用了顶层 `msprof` 而不是子命令 | 用 `msprof op ...` |
| 采到的不是 `main_kernel` | 没给 `--kernel-name` | 加 `--kernel-name=main_kernel` |
| CSV 除 `aiv_time` 外全 0 | 设备被占用，PMU 没采到 | 与 `trace.json` 对账，作废重跑 |
| 精度 `assert_close` 失败 | 公式写错或 mask 用错 | 对照 4.3 提示检查三个 TODO |

---

## 十一、思考题

1. SIMT 版的 vector 时间为什么比 SIMD 版长？从 lane 宽度和 `expf` 的实现解释。
2. 两版的 MTE2/MTE3 占比都很高，有哪些办法降低搬运开销？（可参考第七节）
3. 如果 `block_N` 不是 64 的整数倍，当前写法会出什么问题？如何改？
4. 为什么 msopprof 默认要 5 次 warm-up？去掉会怎样？
5. （进阶）输入改用 `U(-100, 100)`，观察 `sinh_exercise.py` 在
   `88.72 < |x| < 89.41` 的结果，解释与真值的差异。
6. （进阶）说明为什么 `-0` 输入会得到 `+0`，设计一个位级测试。
7. （拓展）把 `sinh_simd_persistent.py` 的 tile 从 64×256 切到 32×256
   （`--block-m 32`），Task 与 64×256 接近，但 MTE2 峰值明显升高，
   从 DMA 事务粒度解释原因。
8. （拓展）固定核数在 1024×1024 下收益≈0，为什么到了 4096×4096 才有 5%？
   两种形状下 block 数分别是多少？

---

## 十二、参考资料

- `tilelang/ascend/language/simd.py` —— SIMD 指令前端定义；
- `tilelang/ascend/language/frame.py` —— `SimdVF` / `SimtVF` 作用域；
- `tilelang/ascend/language/kernel.py` —— Ascend `T.Kernel` 语义；
- `tilelang/ascend/language/copy_op.py`、`allocate.py` —— 搬运与 UB 分配；
- `tilelang/ascend/language/annotations.py` —— `annotate_buffer_versions`；
- `tilelang/language/loop.py` —— `T.Persistent`；
- `tilelang/carver/arch/driver/ascend_driver.py` —— `get_num_vector_cores()`；
- `tilelang/jit/kernel.py` —— `get_kernel_source()`；
- `examples/ascend/example_per_token_cast_to_fp8.py` —— `T.Persistent` + 多缓冲的
  官方样例；
- `sinh_simd_pipelined.py` —— 第七节多缓冲版的完整代码；
- `sinh_simd_persistent.py` —— 第七节固定核数 + 多缓冲版的完整代码；
- CANN 文档《msProf 工具》—— `msprof op`、`--aic-metrics`、各 CSV 字段；
- `perf_data/` —— 本实验已采集的两份原始性能数据与对账说明。
