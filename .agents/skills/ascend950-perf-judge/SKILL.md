---
name: ascend950-perf-judge
description: 从 Python Golden 设计 Ascend 950PR、950DT 算子。支持 TileLang Ascend 和 Ascend C 代码生成、实板编译、精度调试、msOpProf 分析、自动调优与候选交付，调用 CANNBot 交叉核对历史采集并判断何时停止。
---

# Ascend 950 算子评估

本技能在本仓库内调用 [评估程序](../../../ascend950_agent/judge.py)。以仓库根目录运行，输入格式与决策定义见 [设计与使用说明](../../../ascend950_agent/README.md)。

## 选择入口

- 用户要求 TileLang 时优先走 [TileLang 开发与调优](../../../ascend950_agent/tl/README.md)。用 `python -B -m ascend950_agent.tl plan <Golden.py> --spec <规格.json> --out <新目录>` 检查算子契约和候选。未匹配的图明确说明缺口，保留用户要求的编程语言、精度和签名。
- 已授权且空闲的 950 上先用 `tl doctor` 核实环境，再用 `tl run` 完成生成、编译、对照、采集、搜索和独立交付验证。性能任务优先指定两个不同种子，依次执行，记录实际后端及频率策略。遇到错误用 `tl debug` 对首个失败日志分类。只隔离有证据的可恢复错误，不能以降低精度标准通过验收。
- 二维连续 FP32 末轴 Softmax 可用[非对齐示例](../../../ascend950_agent/examples/offline/softmax.py)。同时核对逐点误差、概率区间和最大行和偏差。按 `refinement.json`、`explore/result.json`、`feedback.json` 追踪两次选型及新增对照。计数异常须保留首次记录。探索只决定采集对象，最终结论以独立确认和跨种子回放为准。
- 950 上有 Cube 与 Vector 交接时检查[片上直通](../../../ascend950_agent/tl/CV.md)。分别判断 L0C → UB 和 UB → L1 的可用性，核对双 AIV 分区、布局转换、容量、同步和精度。用 `tl routes` 清点源码端点，MIX 实板运行再核对生成代码、分块及各流水。不要从单个流水占比或 GM 流量倒推直通。用 `tl bridge` 比较一条路径改经 GM 时的影响，区分该对照和整个调优过程的降幅。
- 识别到缩放的 QKᵀ、末轴 Softmax 和 PV 时，核对[单头 FlashAttention 合同](../../../ascend950_agent/tl/Attention.md)。检查两次 L0C → UB、一次 UB → L1、在线最大值变化、分母和旧输出重标定。记录 FP16 权重舍入与 FP64 对照的误差，区分计划流量、生成代码和计数器。保留并披露未解释的小额读写。当前 `tl bridge` 只适用于 MatMul + ReLU 系列。
- 使用 `tl replay` 复核每轮，`tl compare` 对照多个种子。只有验收记录齐全时才交付 solution.py 和 test_solution.py。分别报告独立计时、配对降幅、保留版本和按配对中位数领先的版本。跨轮冲突必须指出。区分 NPU 图回放、ACL 事件和框架端到端口径。
- 需要判断极限时，按[联合复核说明](../../../ascend950_agent/tl/Frontier.md)检查 `frontier/report.md`。用 `tl frontier <运行目录...> --verify <分析目录>` 复算。以 `effects` 的单项配对区间核对收益。MIX 每个采集点含首次最多四次，保留每次异常。流水重叠范围只在同一子块窗口假设下成立，未覆盖时长不能归为同步等待。
- `SEARCH_ONLY` 只支持本轮候选稳定收敛。已有独立物理依据时复制 `limits.json`，只填各轮 `resources`，使用 `tl frontier <运行目录...> --limits <副本> --out <新目录>`。不得用反推的 `required_us`、逻辑流量或微基准补写物理下界。核对所有运行的下界依据后再解释 `NEAR_BOUND`。
- 单头注意力跨查询长度时用 `tl sweep` 检查等分与实际分配的最长轮数，再逐个规格上板。用 `effects` 中只改变 `blocks` 的配对解释分核收益。非均匀分核按每个块实际分配的查询数核对 GM → L1，区分工作量差异和执行拖尾。不得把静态轮数之比当作加速比。
- 需要验证小幅收益时新开 `tl run --fine`，保持初筛 2%，预留至少两轮确认。确认阶段换版后，要求新配对对各旧版的降幅区间下限均超过 0.5%。单头注意力可配合 `--repeat-seed` 和 `--follow-up`，满足条件时追加行修正系数对照，等分最多 24 个候选，非均匀分核含旧版对照最多 32 个。用 `tl select` 复核 `selection/report.md`，只有 `ADOPT` 才建议采用后续版本。`KEEP` 或 `REVIEW` 时保留原版。
- 对支持生成的同形 FP32 逐元素图，按[逐元素实板说明](../../../ascend950_agent/offline/README.md#逐元素实板实验和回放)在已授权且空闲的健康设备运行 `offline.board`。完成后用同一 Golden 和规格加 `--replay` 核对。检查时间顺序漂移，复测时使用新目录并保留前次结论。单次采集只用于诊断。

- 不使用设备时优先读[离线说明](../../../ascend950_agent/offline/README.md)。对静态张量表达式和输入规格，运行 `python -X utf8 -m ascend950_agent.offline plan <Golden.py> --spec <规格.json> --out <新目录>`。已安装可信 CANNBot 时先 doctor，再加 --cannbot 检查配槽。支持生成的图可以加 --check-host。已有目录用 --verify。缺少硬件预算时保留缺项，不将示例场景视为设备事实。
- 离线比较历史 CSV 用 `python -X utf8 -m ascend950_agent.offline profile <目录A> <目录B> --cannbot`。按绝对读写量、绝对耗时、占比解释变化。没有采集身份的历史记录仅作旁证。只将独立确认且可追溯的单方向实板实验通过 remember 存入本地经验目录。
- 950DT FP32 RMSNorm 若契约为连续 x[R,4096]、gamma[4096]、epsilon=1e-6 且只输出 y，按 [RMSNorm 实验说明](../../../ascend950_agent/rmsnorm/README.md)先执行 plan。使用 simulate 和 trace 检查单核设备代码。在已授权且空闲的健康设备上用 collect 自动验证九个版本、采集 msOpProf、搜索并独立确认。完成后用 replay 核对全流程，区分单变量实验与多变量 control。若契约不匹配，不得替换用户的精度、输入或输出。仿真记录不能当作上板性能证据。
- 需要标定时读[微基准说明](../../../ascend950_agent/bench/README.md)。先预览计划，再在已授权且空闲的设备上运行 collect。使用 report 核查多轮原始记录。自动接入时给 judge 传入每一轮的 `--calibration`，不要挑最快轮次。轮换地址不能直接当作冷缓存。标定只产生经验参照。
- 只有 golden 或源码时，列出输出契约、不可省略的读写和至少一个可替代的计算流。按实际命中的分支计算各自的流量、指令、最重核和临时空间。输出缺少的测试证据与优先实验。
- 有上板 CSV 时，用 `python -X utf8 ascend950_agent/judge.py --profile <单次采集目录> --json`。多个目录重复传入 `--profile`。先核对设备与版本、输入、缓存及采集范围。无法绑定来源时保留为旁证。
- 有冻结的用例与测试记录时，按说明生成每个关键场景的输入文件，用 `python -X utf8 ascend950_agent/judge.py <用例文件...> --json` 做一次联合判断。以程序的数值、状态和决策为准。不要为了通过调整精度、目标、样本或物理上界。

## 离线角色与交接

1. 分析角色核对 graph 和 analysis 的输入输出、有效子图、归约轴、广播和数据类型。遇到不支持的语义，保留原 Golden，明确缺口，禁止静默改写参考结果。
2. 设计角色核对 design 的每块边界、物化值、工作区和槽位大小。查阅本机 ops-design-paradigms、ascendc-tiling-design 时只取匹配的算子族和语言。将尚未核实的实现约束写入待办。
3. 开发角色按 next 固定一个改动，从 generated 中选对照与候选。若为空，按 handoff 补充设计。不得将未验证的源码称为可部署版本。
4. 评审角色独立复算，核对反证条件，记录未决风险。CPU 结果、配槽通过、历史采集均不得升级为实板验收。完整 CANNBot 性能调优工作流只在另有明确具体调优任务、环境与基线齐备时派发。

## 复核与行动

1. 逐项核对记录和原始数据。核实 SKU 是 PR 还是 DT，可用核数、频率和构建标识一致。Block Dim 只表示任务划分。单次 Task Duration 无法代替独立计时。示例仅能推演。
2. 对每项物理下界给出所有合法实现都必须承担的工作量和同边界吞吐上界的独立依据。主动寻找反例，包括缓存命中、广播、融合、跨行重用、不同计算图和重排。任何一项未证实就降为 reference 或 plan。不要替他人签署 reviewer、回填历史场景标识或把微基准吞吐写成物理上界。
3. 用绝对工作量和时间解释占比变化。每次给出优先级最高的一个实验，写清改动、保持不变的条件、预计改变的计数器、墙钟验证方式及会推翻假设的结果。收益不可量化时写未知。
4. 分场景报告物理证据、经验参照、搜索动作和缺口。只有真实材料经复核且 eligible_near_bound 为真时，才能陈述在指定假设和阈值下接近极限。未列出的 shape 或其他 SKU 不能沿用结论。STOP_SEARCH 和 BUDGET_EXHAUSTED 均不证明最优。
