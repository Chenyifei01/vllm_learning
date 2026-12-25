# 从 Golden 到 TileLang Ascend 实板交付

`python -m ascend950_agent.tl` 将受支持的张量图生成为独立 Python 模块，调用 TileLang 编译，用两组输入验证正确性，读取 msOpProf，按瓶颈优先尝试候选并独立确认。最后用另一进程加载交付模块，运行 PyTorch 对照。下文命令均在仓库根目录执行。

## 先离线查看代码

```bash
e=ascend950_agent/examples/offline/rmsnorm
python -B -m ascend950_agent.tl plan "$e.py" --spec "$e.json" --out ascend950_agent/runs/rms-design
```

规划只用 Python 3.10+ 标准库，回放和测试还需 NumPy。每次选择新目录。先看 `design.md` 和 `plan.json`，再看每个候选的 `v*.py`。可将示例换成 [融合多项式](../examples/offline/fused.py) 或 [sinh](../examples/offline/sinh.py)。自定义规格参考 [fused.json](../examples/offline/fused.json)，准确填写每个输入、目标 SKU、可用 AIV 数量和扣除预留后的 UB 数据空间。不得直接套用示例预算。

| 自动生成范围 | 限制和可尝试的变化 |
|---|---|
| [逐元素融合](point.py) | 1 至 4 个同形连续 FP32 输入，单输出。支持加、减、乘、平方、负号、exp、sqrt、sinh 和有限标量常数，1 至 12 步，总元素数是 64 的倍数。比较 SIMD、SIMT、tile 和流水级数，至多 8 个版本。 |
| [RMSNorm](rms.py) | 与[示例](../examples/offline/rmsnorm.py)同构的 x[R,D]、gamma[D]、末轴均方加正 epsilon、rsqrt、缩放，仅输出 y。连续 FP32，D 为 128 至 4096 的 2 次幂。尝试两种逻辑块数、每次 1 或 2 行、单级或双级流水、SIMT 归约和显式 SIMD 归约，至多 16 个版本。 |
| [Softmax](softmax.py) | 单输入二维连续 FP32，有限值，末轴归一化。D 为 1 至 8192，支持非对齐尾部。可用 `x.softmax(-1)`、`torch.softmax(x, dim=-1)` 或[稳定分解](../examples/offline/softmax.py)。初始最多 8 个版本，结合两次采集最多 24 个。 |
| [Cube 与 Vector 直通](CV.md) | 连续 FP16 矩阵，FP32 累加与输出。支持 MatMul + ReLU 和左输入带前置 ReLU 的两种图。生成 L0C → UB 及 UB → L1 通路，检查 PTO 生成代码和 1:2 MIX 采集，可逐个方向测量改经 GM 的影响。 |
| [FlashAttention 前向](Attention.md) | 单头、无掩码，连续 FP16 输入，头维 128，FP32 输出。按 KV 块在线更新 Softmax 和输出，检查 C → V → C → V 三次交接。可用 `tl sweep` 批量检查查询长度的分核。等分时最多 16 个版本，行修正系数实验最多 24 个。非均匀分核增加配对对照后分别最多 20、32 个。 |

每类最多 2²⁴ 个输出元素。均匀整除分块不丢弃尾部，某些质数形状的并行度可能很低。流水条件或数据缓冲预算不满足时排除相应组合。静态解析不执行传入的 Python，也不编译用户目录里保存的头文件或候选。未支持的图可走[离线分析](../offline/README.md)，无法据此承诺生成或验证该算子。当前入口不接受任意外部 TileLang 工程。

## 实板运行

在一张健康、空闲的 950 上加载 CANN。使用带 `tilelang.ascend.language`、SimdVF、SimtVF 的 TileLang Ascend 发行版、匹配的 torch 与 torch_npu、NumPy，并确保 asys、bisheng、msopprof 和 PTO 的 ptoas 在 PATH。程序要求 asys 只报告一个 3510 目标，并与运行时完整型号、规格和 AIV 数交叉核对。当前实测为 950DT 和 PTO，其他环境仍需单独验证。启动前设置后端，生成的源码不绑定后端。

```bash
export TILELANG_DEFAULT_TARGET=pto
python -B -m ascend950_agent.tl doctor
e=ascend950_agent/examples/offline/softmax
r=ascend950_agent/runs/tl-softmax
python -B -m ascend950_agent.tl run "$e.py" --spec "$e.json" --device card-A --frequency default --out "$r" --seed 950 --repeat-seed 2027 --batches 56 --rounds 3
python -B -m ascend950_agent.tl replay "$r/seed-950"
python -B -m ascend950_agent.tl compare "$r/seed-950" "$r/seed-2027"
python -B -m ascend950_agent.tl frontier "$r/seed-950" "$r/seed-2027" --verify "$r/frontier"
```

`--device` 是匿名标签，`--frequency` 是实际频率策略的记录。程序使用唯一可见设备 0，不改频率。省略 `--repeat-seed` 时直接向 `$r` 写一轮结果。多种子模式逐个运行，保留全部记录和 `comparison.json`。每个种子另用其后继种子复验，默认 40 批，允许 20 至 128 批。默认最多两轮确认，`--rounds` 可选 1 至 3。

完成交付验证后，`run` 自动在 `$r/frontier/` 写入[性能极限评估](Frontier.md)。先看 `report.md` 的联合判定，再查各轮配对和采集。单种子可用于诊断，跨种子结论至少需要两个不同种子。

- `--fine` 保持探索和初筛门槛为 2%，将独立确认换版门槛设为 0.5%。确认阶段换版后须用新批次复验，相对每个被替换版本的配对降幅区间下限均须超过 0.5%。为换版留出至少两轮确认。默认与精调实验分开复核。
- `--follow-up` 需要 `--repeat-seed`。当前仅在[单头注意力](Attention.md)满足条件时追加一次双种子实验，写入 `$r/follow-up/`。可同时启用 `--fine`。原实验完整保留。追加成功后读 `$r/selection/report.md` 判断是否采纳，可用 `select` 离线复核。

## Softmax 如何用采集结果生成下一批代码

[示例规格](../examples/offline/softmax.json)为 1001 × 4093。每次只读写一行的 4093 个有效元素。SIMT 在归约前把多出的 3 个位置设为负无穷。SIMD 的最后一个向量有 61 个有效元素，掩码排除其余位置，防止填充值改变最大值或分母。输入与输出缓冲按填充后的行宽和流水级数预算。

1. `plan.json` 和 `design.md` 列出初始版本。先采集 v0，根据向量或标量、搬运、块间不均衡信号分别尝试倒数乘法、三级流水、另一组整行分块。新增版本和采集摘要写入 `refinement.json`。
2. `explore/` 记录独立的编译、验证和随机配对。对探索优选版再次采集。若仍为 v0 则复用原采集。根据新信号补充对照，`feedback.json` 记录选型与参数。分块和搬运可能互相影响，在这两个方向上都尝试匹配的分块与流水组合，避免仅因最大块耗时与均值之比跨过 1.3 而漏测另一个方向。已测组合和超预算组合跳过。
3. `settings.json` 冻结扩展后的设计摘要与顺序。重新验证所有版本，独立筛选、确认并复验，探索样本不会进入验收。最终版本变化时另采集。两次生成后结束扩展，确认预算由 `--rounds` 控制。不同种子若产生不同候选集合，`compare` 拒绝合并，保留各自结论。
4. 计数缺失或明显低于单次读取量时保留原始采集，最多补采一次。D ≥ 128 时，搬运计数超过计划两倍、向量或读入耗时缺失或为零也触发补采。原始资料在 `profile-vN-first/`。再次异常则停用该采集的生成建议。此过程不丢弃任何图计时批次。

[精度检查](softmax_contract.py)使用分块 FP64 参考值，覆盖全负尾峰、全等、极端差值、并列峰值和近均匀分布。除逐点容差外，每个结果都须有限且位于 [0, 1]，每行用 FP64 求和后与 1 的绝对偏差不得超过 1e-5。逐点通过但行和超限的版本同样不能计时。独立交付测试使用 PyTorch FP64 对照。

## 调试和交付

只使用包含 `verified.json` 且回放通过的目录。打开 `report.md` 查看每项配对及异常。收敛版本写到 `selected/`，仍需复测、补实验或改设计时写到 `candidate/`。两个目录都带 `solution.py` 和 `test_solution.py`。在相同环境中可运行 `python "$r/seed-950/selected/test_solution.py"`。用 Python 导入相应目录下的 `solution` 并调用 `solution.run(*inputs)`，输入须与原签名的形状、顺序和 dtype 一致。当前为前向推理，首次调用编译，后续复用。

```bash
python -B -m ascend950_agent.tl debug "$r/seed-950/tune.log" --stage compile
# MIX 在同一采集点连续 4 次未通过时，可用失败目录离线排查
python -B -m ascend950_agent.tl debug "$r/seed-950"
```

- [诊断](debug.py)只输出分类和检查步骤，原始日志留在本地。运行失败先看 `failure.json` 和对应日志。设备故障、越界或基线不正确终止实验。直接检测到尚未编译和启动时的特定选卡错误，最多重试两次。已采样时禁止自动丢弃后重跑。
- 每个 MIX 采集点首次采集后最多补采三次。逐次保留异常记录，达到上限仍异常则停止。采集次数与 `--rounds` 控制的独立计时确认轮数分别计算。
- [失败目录诊断](capture_failure.py)从 Golden 和规格恢复基线、探索或最终候选，按固定路径重读四份 CSV 采集并核对诊断摘要。双种子外层目录只有一个失败种子时可自动定位。结果中的 `ZERO_TIME` 标出零耗时字段，`GM_TO_L1` 提示核对搬运计数，`UNCONFIRMED_PAIR` 表示额外配对读写缺少相邻采集确认。例如第 1 次和第 4 次分块相同，中间出现异常，仍不能配对。诊断命令成功仅说明重现了失败，`action` 仍为 `stop`。命令不会运行内核、补采或导出版本。
- 已识别的非基线 UB、流水、降级编译失败可隔离，保留诊断并试其他版本。向量算子按 `2e-6 + 1e-5 × abs(reference)` 逐点检查。MatMul + ReLU 使用[可精确累加的输入和随机 FP16 交付测试](CV.md)。[注意力](Attention.md)按 FP16 中间权重单独设置容差。`checks.json` 记录首错坐标、最大误差和非有限数。精度失败不能进入计时。数据保护区和只读输入复查不能代替专门的内存检查。
- [回放](replay.py)无需 NPU。它重新生成代码与输入，核对源码、生成产物摘要、采集 CSV、全量验证记录、计时顺序和样本摘要，重算筛选与留出决策。不会执行目录中的 Python。它无法鉴别伪造的原始记录。不同平台数学库若导致参考摘要不一致，应在原环境复核。
- 可用 `python -m ascend950_agent.offline profile <profile-v0目录> <另一版本目录> --cannbot` 在本地交叉核对任务名和时长。日志、采集和构建元数据可能包含本机路径及版本信息，请保留在 runs 目录。

## 怎样解读优化结果

1. 单独采集基线和最后保留的版本。以完整 kernel 名、Block Dim、生成码、后端、输入和输出绑定到同一实验。基线流水信号决定单变量候选顺序。向量算子 GM 到 UB 合计低于已知计划读取量一半时忽略该建议。MIX 按 AIC 和 AIV 分组并校验计划 GM 到 L1 读取量。采集只用于诊断。
2. 每个通过精度的版本都要验证 NPU 图回放。每图 32 次启动，每批预热 3 次图回放，再用同流事件计时 1 次回放并除以 32。该协议不含编译、主机装载、输入拷贝和 Python 单次调用开销。不要与独立 ACL 启动或框架端到端时延直接比较。
3. 筛选只用 8 对随机 AB/BA。配对降幅中位数超过 2% 才更新保留版本。另行冻结确认顺序，独立测量基线并与所有通过验证的对照配对。按候选数和预设最大轮数校正区间。发现更优版本则换版复验，区间未决或漂移时在预算内增加批次。不会把多轮原始样本拼成单次验收。
4. `compare` 单列实际配对中位数领先的版本和按阈值保留的版本。构建、设备或协议不同则拒绝合并。同一保留版本跨轮独立中位数相差超过 5%、版本不一致或有未收敛实验时，保持复测或继续搜索。
5. `frontier` 按运行数再次校正区间，核对换版收益并检查物理约束。跨轮时延稳定与接近物理极限分别判断。`STOP_SEARCH` 只覆盖本轮候选集合，`NO_BOUND` 表示缺少物理下界。证据模板、各状态含义与复核命令见[性能极限评估](Frontier.md)。
