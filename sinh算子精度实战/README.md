# Sinh 算子精度实战（TileLang / Ascend）

以 `sinh(x) = (e^x − e^(-x)) / 2` 为题的课程样例：精度上练
**上溢窗口**和**近零抵消**，性能上用 msopprof 采集 vector / 搬运各 pipe 的占用。

任务组织（实验文档以本节为准）：

- **学员入口**：`sinh_exercise.py`（填空，TODO 1~3 必做、TODO 4 选做）；
- **必做**：fp32、tile 128×256、显式 SIMD（`T.SimdVF` + `T.simd.*`），参考实现见 `sinh_simd.py`；
- **选做**：同样切分下的 SIMT 写法（`T.SimtVF` + `T.Parallel`），见 `sinh_simt.py`；
- **拓展**：多缓冲（`sinh_simd_pipelined.py`）与固定核数 + 多缓冲
  （`sinh_simd_persistent.py`），两版对照。

`sinh_simd_2d.py` / `sinh_advanced.py` 保留了更早的 bf16 与多路线版本，供扩展阅读。

Ascend 后端没有 sinh 硬件指令（`T.sinh` 只有 CUDA 模板），所以所有路线都手写
fp32 exp 公式，差别只在“谁来做分 lane”。

## 目录

| 文件 | 说明 |
|---|---|
| `Sinh精度实战教程.md` | 主文档：任务书、向量寄存器模型、代码逐段讲、上溢窗口、golden/验收、实测表、练习 |
| `Sinh算子实验文档.md` | 实验手册：算子公式与规格、待补全代码、msprof 采集与解读、API 定义、报告要求 |
| `sinh_simd_2d.py` | 基础篇参考实现：2D、bf16、`T.simd.vcvt/vexp/vneg/vsub/vmuls` |
| `sinh_advanced.py` | 进阶篇：fp32 + SIMD、bf16/fp32 + SIMT |
| `sinh_simd.py` | 单 kernel 的显式 SIMD 写法：`T.SimdVF` + `T.simd.vld/vexp/vneg/vsub/vmuls/vsts` |
| `sinh_simt.py` | 单 kernel 的 SIMT 写法：`T.SimtVF` + `T.Parallel`，就地计算，打印 PASS |
| `sinh_exercise.py` | 学员填空文件：`--mode simd` 必做 TODO 1~3，`--mode simt` 选做 TODO 4；`--print-ub` 打印 x_ub 调试 |
| `sinh_exercise_answer.py` | 讲师标准答案：结构同 `sinh_exercise.py`，四个 TODO 已填好（勿下发给学员） |
| `sinh_simd_pipelined.py` | 拓展一：只做多缓冲（子块 + `T.Pipelined` + 多版本 UB），grid 不变，可调 `--sub-m/--num-stages` |
| `sinh_simd_persistent.py` | 拓展二：固定 56 个 AIV + `T.Persistent` + 多缓冲，可调 `--block-m/--num-stages` |
| `sinh_ordinary.py` | 普通写法：kernel 主体只写 `T.tile.exp/mul/sub`，不出现线程、lane、mask |
| `run_prof.sh` | 一次性采集 SIMD / SIMT 两版的 CCE 源码 + msopprof 性能数据 |
| `perf_data/` | 两份干净的 msopprof 原始采集（CSV + trace.json），附对账说明 |
| `test_sinh_accuracy.py` | 两篇共用的精度套件：fp64 真值、ULP、分布覆盖、特殊值、padding、反向断言 |

## 环境

- Ascend NPU（实测 Ascend 950DT），CANN 9.3.0，`torch_npu` 可用；
- 已安装 tilelang（能 `import tilelang.ascend.language`）；
- 在**本目录下**运行。

## 快速开始

> `sinh_simd.py` 与 `sinh_simd_pipelined.py` 的默认形状已改为 **4096×4096**
> （512 个 block，约 9 个 block/核，流水图有多轮迭代）。复现下面 1024×1024
> 的受控表时显式加 `--m 1024 --n 1024`。

```bash
# 1) 基础篇：原始测试形态 [8,2048]、U(-3,3)
python sinh_simd_2d.py

# 2) 进阶篇：fp32 SIMD 与 SIMT 两条路径
python sinh_advanced.py

# 3) 学员填空：`sinh_exercise.py` 里把 `...` 换成表达式后运行
python sinh_exercise.py --mode simd   # 必做
python sinh_exercise.py --mode simt   # 选做

# 调试：打印 0 号 block 即将写回 GM 的 x_ub（32768 行，仅调试用）
python sinh_exercise_answer.py --print-ub

# 4) 拓展一：只做多缓冲（64×256 子块、2 级流水）
python sinh_simd_pipelined.py

# 5) 拓展二：固定核数 + 多缓冲（64×256 tile、2 级缓冲为默认）
python sinh_simd_persistent.py
python sinh_simd_persistent.py --block-m 128 --num-stages 1   # 只开固定核数

# 6) 单文件对比：SIMD / SIMT / 普通 tile 写法（均为 rtol=atol=1e-5，打印 PASS）
python sinh_simd.py
python sinh_simt.py
python sinh_ordinary.py

# 7) 完整精度报告（4 条实现 × 7 种分布，约 2 分钟）
python test_sinh_accuracy.py
```

`test_sinh_accuracy.py` 打印 case × variant 的表；末尾对正确实现做正向断言，
对固定阈值验收做反向断言（必须暴露它判错的地方）。正常退出码为 0。

## CCE 源码与性能采集（可选）

两个单 kernel 样例在 `__main__` 里都加了
`print(kernel.get_kernel_source())`，直接运行即可看到后端生成的 CCE：

```bash
python sinh_simd.py   # 打印 SIMD 版 CCE，再跑精度
python sinh_simt.py   # 打印 SIMT 版 CCE，再跑精度
python sinh_exercise.py --mode simd   # 学员补全后同样打印 CCE
```

关键差异在生成的 kernel 里一目了然：

- SIMD 版生成 `__simd_vf__ void main_kernel_simd_vf_0(...)`，函数体是
  `simd_inst::vlds_norm / vexp / vneg / vsub / vmuls / vsts_norm`，
  由 `pset(32)` 得到 64 个 fp32 lane；
- SIMT 版生成 `__simt_vf__ __launch_bounds__(1024) void main_kernel_simt_vf_0(...)`，
  函数体是 `threadIdx.x` 寻址的 `float2` 读写和标量 `expf`。

性能采集用 `msprof op`（即 msopprof 子命令），kernel 名是 `main_kernel`：

```bash
msprof op --output=msprof_simd --kernel-name=main_kernel \
  --aic-metrics=Default,PipeTimeline python sinh_exercise.py --mode simd

msprof op --output=msprof_simt --kernel-name=main_kernel \
  --aic-metrics=Default,PipeTimeline python sinh_exercise.py --mode simt

msprof op --output=msprof_pipe --kernel-name=main_kernel \
  --aic-metrics=Default,PipeTimeline python sinh_simd_pipelined.py

msprof op --output=msprof_persist --kernel-name=main_kernel \
  --aic-metrics=Default,PipeTimeline python sinh_simd_persistent.py
```

`--kernel-name` 必须给：进程里先跑的 `torch.randn` 会下发
`StatelessRandomNormalV3_*`，不给名字会去采那个 kernel。
指定 `Default,PipeTimeline` 后，报告在 `msprof_*/OPPROF_*/` 下，
其中 `PipeUtilization.csv` 是各 pipe 占用，`trace.json` 是 SCALAR / MTE2 /
VECTOR / MTE3 的 pipe 时间线（MindStudio 里可视化）。

实测（Ascend 950DT，32 个 block，1024×1024 fp32，1650 MHz，两版背靠背各跑一次，
原始数据见 `perf_data/`）：

| 版本 | Task Duration | AIV time 均值 | vec 占用 | MTE2 占用 | MTE3 占用 | 标量占用 |
|---|---|---|---|---|---|---|
| SIMD | 7.558 us | 6.000 us | 21.4% | 35.7% | 25.6% | 6.6% |
| SIMT | 10.153 us | 8.854 us | 38.4% | 27.0% | 16.5% | 8.1% |

SIMT 版**不是**没有 vector 时间：它的计算同样由 vector pipe 承担，只是 profiler
按执行模式分开统计——

- SIMD 版：`aiv_vec_ratio = 21.4%`，全部计入 `aiv_vec_vf_ratio`（SIMD-VF），
  `aiv_vec_simt_vf_ratio = 0`；
- SIMT 版：`aiv_vec_ratio = 38.4%`，全部计入 `aiv_vec_simt_vf_ratio`（SIMT-VF），
  `aiv_vec_vf_ratio = 0`。

SIMT 的 vector 占用反而更高：`float2` 运算按每线程 2 lane 执行，`expf` 也不像
`vexp` 那样一次 64 lane，指令效率更低，这是它总时长更长的原因之一。
设备共享时时长有 10% 级抖动，两版对比看趋势，不要抠单次绝对值。

4096×4096 的 SIMD / SIMD 多缓冲流水采集已放在 `perf_data/simd_4096/` 与
`perf_data/simd_pipelined_4096/`（54.936 / 47.192 us，512 个 block，
约 9 个 block/核；流水图有多轮迭代）。

**拓展一：只做多缓冲**（`sinh_simd_pipelined.py`）把每核 128×256 切成
64×256 子块，用 `T.Pipelined` + 多版本 UB 让搬入 / 计算 / 搬出重叠，grid 不变。
**拓展二：固定核数 + 多缓冲**（`sinh_simd_persistent.py`）再把 grid 固定成
56 个 AIV（`get_aiv_num()`），每个 core 用 `T.Persistent` 领 tile。

同一采集窗口内的受控对比（1024×1024，必做版同窗口 6.040 us）：

| 版本 | Task Duration | 说明 |
|---|---|---|
| 必做版 128×256 单缓冲 | 6.040 us | 基线 |
| 拓展一：64×256×2 | 4.754 us（−21%） | 多缓冲 |
| 拓展二：56 核，64×256×2 | 4.711 us（−22%） | 固定核数 + 多缓冲 |
| 拓展二：56 核，64×256 单缓冲 | 6.54~6.58 us（+8%） | 小 tile 无多缓冲，DMA 变碎 |
| 同 tile 只固定核数（128×256） | 6.18~6.40 us | 噪声内，基本持平 |

把核数（32）、搬运块（64×256）、版本数（2）对齐后，`T.Pipelined` 子块版与
`T.Persistent` 版只差 0.4%，性能等价；固定核数单独用基本持平（同 tile），
收益只在大规模下与多缓冲组合时出现（4096×4096：48.349 → 46.001 us，5%）。
另外设备状态会让绝对时长漂移 20%（同一份必做版早上 7.558 us、中午 6.040 us），
**对比必须在一轮采集内完成**。详见实验文档第七节。

**采信前先对账**：同一个 OPPROF 目录里，`PipeUtilization.csv` 的
`aiv_vec_time / aiv_mte2_time / aiv_mte3_time` 应与 `trace.json` 中
VECTOR / MTE2 / MTE3 的区间长度一致。对不上（例如 vec_time=0 而 trace 里有
3.4 us 的 VECTOR）就说明这次采集数据是坏的——设备上有别的 NPU 任务时出现过，
且 msprof 仍会打印 `All task success`。这种数据直接作废重跑，不要照着填表。

## 核心结论

1. **定义域内 bf16 是精确的**：`U(-3,3)`、`U(-1,1)` 上 0 ULP，
   `normal(0,1)` 最多 1 ULP；SIMD 与 SIMT 逐位相同。
2. **上溢窗口是唯一的结构性错误**：`88.72 < |x| < 89.41` 时 `e^x` 先溢出，
   而 `sinh(x)` 仍可表示；`U(-100,100)` 上 bf16 有 315 个、fp32 有 436 个不符。
   换 `e^(x−ln2)` 只能把阈值推到 89.41，再往后结果本身就该是 `inf`。
3. **近零抵消让 ULP 失去意义**：绝对误差只有 ~1e-7，但 `x → 0` 时
   bf16 ULP 上万、fp32 ULP 达 8.6e8；固定 `1e-3` 阈值对此完全放行。
4. **固定阈值验收连正确结果都判失败**：`sinh(100)` 双方都是 `inf`，
   但 `inf − inf = NaN`，任何 atol/rtol 比较都过不了。
   正确的做法是把非有限值从算术比较里拿出来，单独判类型。
