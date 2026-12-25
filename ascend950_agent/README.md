# Ascend 950 算子开发与性能评估 Agent

**[TileLang 快速开始](tl/README.md)**　从 Python Golden 与张量规格生成 SIMD、SIMT 和 MIX 候选，检查编译与精度，读取 msOpProf，独立计时并交付带 PyTorch 对照的前向算子。支持连续 FP32 逐元素融合、特定末轴 RMSNorm、二维末轴 Softmax，以及 FP16 输入的 [MatMul + ReLU 直通算子](tl/CV.md)和[单头 FlashAttention 前向](tl/Attention.md)。实板验证环境为 950DT 和 PTO。

```bash
python -B -m ascend950_agent.tl plan ascend950_agent/examples/offline/softmax.py --spec ascend950_agent/examples/offline/softmax.json --out ascend950_agent/runs/first-tilelang
```

实板先运行 `doctor`，再用 `run --repeat-seed` 追加独立输入和跨轮检查。主机可运行 `plan`、`debug`、`replay`、`compare`、`frontier` 和 `select`。详细契约和每轮输出见[开发说明](tl/README.md)。

**[TileLang 性能极限复核](tl/Frontier.md)**　从实验目录的 `frontier/report.md` 查看配对收益、跨种子稳定性和 MIX 流水重叠范围。`SEARCH_ONLY` 仅说明本轮候选已稳定收敛。可另附经复核的物理下界，用 `frontier --limits` 检查剩余时延降幅上限能否收窄到 5%。要继续验证小幅收益，可在新实验中启用 `run --fine`。[单头注意力](tl/Attention.md)还可用 `--follow-up` 按证据追加一轮对照。

给定一个算子、一组输入和一块特定配置的 950，Agent 要回答两个独立问题。

1. **还有多少时间可能省掉？** 有可信的物理下界时，给出剩余耗时降幅的保守上限。缺少下界时，保留经验对照和证据缺口。
2. **下一轮值得做什么？** 根据计时不确定性、已试方向和剩余假设，选择继续、换方案、复测或停止。一次搜索结束后仍可能发现更好的算法。

Agent 由 [Codex 技能](../.agents/skills/ascend950-perf-judge/SKILL.md)、Python 评估器、[950 设备微基准](bench/README.md)、[Golden 设计与代码生成](offline/README.md)、[TileLang 开发与调优](tl/README.md)和 [RMSNorm 搜索程序](rmsnorm/README.md)组成。Codex 读取 Golden、代码和实验记录，解释哪些工作不可省略。评估器负责流量、模型时间、区间和停止判断。Softmax 的实板流程还会根据基线与探索优选版的计数器补充候选。未覆盖算子的编译、正确性验证和计时仍由外部测试程序负责。程序不能验证物理假设和测试报告的真实性。

## 没有设备时从 Golden 开始

[离线设计 Agent](offline/README.md)静态解析 Python Golden，生成计算图、每核切分、数据缓冲预算及下一轮实验。已支持部分 FP32 逐元素融合的 Ascend C 代码生成和主机验证。另可通过本地 CANNBot 复核槽位分配、分析历史 CSV，并检索已确认的配对实验经验。

```powershell
python -X utf8 -m ascend950_agent.offline doctor
python -X utf8 -m ascend950_agent.offline plan ascend950_agent/examples/offline/fused.py --spec ascend950_agent/examples/offline/fused.json --out ascend950_agent/runs/first-design
```

## 实板实验和离线回放

同形 FP32 逐元素表达式可以用 [offline.board](offline/README.md#逐元素实板实验和回放) 从 Golden 直接生成、编译、验算和测量候选。使用 `--replay` 在无设备主机上核对原始日志和 CSV，重算判定。对双缓冲有收益的场景仍需验证其他关键输入。

实板入口对已知的稠密搬运计划检查 GM 到 UB 计数。导出 KB 按 1024 B 换算，若合计低于计划读取量的一半，会提示重新采集。这个比例是用于排查计数异常的经验阈值，只适用于这两类明确从 GM 加载到 UB 的实现。请勿套用到主存流量、命中率或峰值利用率。回放旧记录时保留当时的实验顺序并报告异常。独立事件计时仍单独判定。

950DT 上的 FP32 RMSNorm 支持固定列宽 4096。用 `python -m ascend950_agent.rmsnorm plan --aiv 56` 离线查看工作量和 9 个候选。需要 NumPy。按[实验说明](rmsnorm/README.md)用 simulate 复核设备代码或用 collect 运行实板搜索。程序根据单独采集的 msOpProf 数据安排实验，用独立配对计时判断收益。多变量对照的 direction 可填 control，能够触发复测和复验，但不能替代算法、分块或流水的单变量实验。

## 先运行三个例子

从仓库根目录运行，Python 3.10 以上，无需安装其他包或连接 NPU。

```powershell
python -X utf8 ascend950_agent/judge.py ascend950_agent/examples/add_demo.json
python -X utf8 ascend950_agent/judge.py ascend950_agent/examples/rmsnorm_demo.json
python -X utf8 ascend950_agent/judge.py --profile 1216didi_tilelang_training/assets/data/prompt_logprobs_hybrid_trace/OPPROF_20261210075640_OKTYIOALNZOBPOHM
```

| 输入 | 预期判定 | 如何理解 |
|---|---|---|
| [Add 模拟数据](examples/add_demo.json) | NEAR_BOUND，STOP_NEAR_BOUND | 假设存在 62.915 μs 的物理下界，计时区间上端为 65.3 μs，剩余降幅上限约 3.65%。所有芯片参数及计时均为演示假设 |
| [RMSNorm 模拟数据](examples/rmsnorm_demo.json) | NO_BOUND，NEAR_REFERENCE，STOP_SEARCH | 接近搬运参照，三个方向的候选都达不到 2% 降幅，停止这一批搜索。物理下界仍未知 |
| [950DT 历史采集](../1216didi_tilelang_training/assets/data/README.md) | INSUFFICIENT_EVIDENCE，COLLECT_EVIDENCE | 可以诊断工作量和流水，缺少独立计时以及下界证据 |

追加 `--json` 给自动化调用。多个用例文件可一次传入。多个采集目录分别加 `--profile`，只产生独立的诊断，绝不混入验收计时。退出码 0 表示解析成功，决策看每例的 `bound_status`、`reference_status`、`search_action` 和 `eligible_near_bound`。输入格式或场景冲突返回 2。

## 一次真实诊断如何改变优化方向

同一个 prompt_logprobs 算子，950DT，N=K=4096。下表从仓库三份冷 L2 单次采集的 OpBasicInfo、PipeUtilization 和 Memory 重新计算。明细行均值未按周期加权，KB 保留导出单位。

| 版本 | Task Duration | MTE2 周期占比均值 | Scalar 周期占比均值 | 主存读取计数合计 |
|---|---:|---:|---:|---:|
| [纯 SIMD](../1216didi_tilelang_training/assets/data/prompt_logprobs_pure_simd_trace/OPPROF_20261210081836_WTCNWUZYPQJGRJQC) | 81.684 μs | 69.1% | 6.2% | 131,345.5 KB |
| [SIMD + SIMT](../1216didi_tilelang_training/assets/data/prompt_logprobs_hybrid_trace/OPPROF_20261210075640_OKTYIOALNZOBPOHM) | 40.080 μs | 69.6% | 4.3% | 66,293.0 KB |
| [SIMD + 串行标量](../1216didi_tilelang_training/assets/data/prompt_logprobs_serial_trace/OPPROF_20261210075742_JIVJXJMONBDJFPXA) | 52.267 μs | 31.8% | 54.3% | 66,158.0 KB |

**先查多读了多少，再查搬运是否够快。** 前两行 MTE2 占比相近，读取计数相差约一倍。结合[实现](../1216didi_tilelang_training/assets/code/prompt_logprobs_trace.py)，纯 SIMD 版本为筛出目标值而载入整行 logprobs。每行都有命中时，整行读取相对每行取一个 FP32，逻辑上多读 `4096 × (4096 - 1) × 4 = 67,092,480 B`。缓存行粒度会改变实际主存流量。

下一轮固定输入与索引扫描，只切换取值方式，对照读取字节、标量周期和独立计时。若读取下降、耗时不变，就检查离散访问延迟和依赖。后两行读取量相近，串行版的标量周期占比更高，值得单独验证。三份记录只能提出假设，无法给出普适加速比。不要与仓库的 do_bench 热态数据拼成一个样本组。

## 从 golden 到时延约束

### 1. 冻结待解的问题

每一个形状、精度、内存布局、输入分布、允许的近似、输出契约、融合边界、缓存策略和芯片配置构成一个评估场景。记录返回值、是否允许原地修改、舍入次序、NaN/Inf、空输入和尾块行为。确认代码实际命中的 tiling 和模式。先查精度、越界和同步错误，再评价快慢。

把 golden 中的临时张量与接口必需的输出分开。以 RMSNorm 为例，若只返回 y，平方、均值和归一化中间量通常不要求写回 GM。长行放不进 UB 导致当前实现重读 x 时，重读先计入本方案成本。只有排除分块归约、寄存器驻留、重算等合法替代方案后，才能把它视为不可避免的工作。

### 2. 维护三个独立的量

| 模型 | 需要什么证据 | 允许的推断 |
|---|---|---|
| `bound` 物理下界 L | 所有合法方案都需要的最小工作量 W 和同边界吞吐上界 P，另附必要性、容量依据及复核人 | 任何合法实现至少耗时 W/P。多个约束取最大值 |
| `reference` 经验参照 R | 同 SKU、规模、冷热、读写比、对齐、并发和频率下的微基准，或同语义强基线 | 当前耗时离参照还有多远。更快的实现可以突破参照 |
| `plan` 方案估算 | 当前代码的重读、指令、实际分核、同步和时间模型 | 定位可优化资源。改变计算图后需要重算 |

同组的多个条款取最大时间，保留全部明细。资源之间可能并行，不能直接相加。共享同一个端口的串行工作先在该项内合并。严格先后依赖可以构成单独的最长路径条款，但要证明每段都不可省略。未知资源可以留空。一个可靠下界足以约束最优时间，一个很松的下界无法保证实际能提速。

**最常见的错误是把逻辑 GM 字节当作一定穿过主存的字节。** L2 可能命中，输出可能延迟写回，冷启动也不自动保证在计时结束前写回。读写合并带宽与单向峰值不能混用。若吞吐来自微基准，最快观测值仍可能被突破。此时填 reference，绝不能靠修改系数让模型贴合当前结果。

### 3. Ascend 950 的建模顺序

| 路径 | 第一轮需要量化的量 | 最值得做的对照实验 |
|---|---|---|
| SIMD / RegBase | GM 与 UB 双向字节、VF 内 UB 与寄存器读写、Cast/Reduce/超越指令、最大核工作量 | 固定访存形状，替换 VF 或减少一次中间结果落 UB，比较绝对耗时 |
| SIMT | 访问分布、活跃线程、分支和离散读写 | 固定数据与命中行，改变访问连续性或线程组织 |
| SIMD + SIMT | 规则扫描和稀疏取值的边界，交接与尾部时间 | 对同一尾部比较串行、SIMD 与 SIMT 三种实现 |
| Cube | 有效矩阵尺寸、补齐计算量、A/B 复用、L1/L0 和写出 | 固定有效工作，改变分块与加载复用。常规稠密 GEMM 的 2MNK 是算法计数，不能无条件认证所有算法 |
| MIX | AIC/AIV 各自吞吐、交接、同步和最慢生产者 | 改变两侧 tile 粒度，观察生产者和消费者是否真的相互等待 |
| 极小 shape | 固定延迟、激活核数、首尾 tile 的填充和排空 | 同作用域测空载或最小 kernel，单列延迟参照，避免重复叠加启动成本 |

950PR 和 950DT 必须单独标定。按实际可用资源取核数。逻辑 block 可以多于物理核。SIMD 的中间值可以留在寄存器里，不能把每个算术操作都按一次 UB 往返估算。[Ascend C 官方 Reg 吞吐表](https://asc.gitcode.com/api/appendix/reg_vector_compute_interface_theoretical_perf_summary.html)给出的是单指令理论并行度。程序内置部分 Add、Mul、Exp、Ln、Sqrt、Div、LoadAlign 组合，只用于方案诊断。每类按最重核元素数除以每周期元素数、向上取整，再除以 AIV 时钟 MHz。缺少最重核数据时假设理想均分。分开列出的指令仍受单双发、指令依赖和尾部掩码限制，不能据此得到完整 VF 的运行时间。

[msOpProf 指南](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/910/devaids/optool/docs/en/user_guide/msopprof_user_guide.md)列出不同产品支持的 Roofline 视图。该版本 950 的 Vector memory unit 视图只支持 SIMT。缺测保留未知，避免从其它产品套用利用率阈值。独立测量用同一计时器，分析用 [msOpProf 字段](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/devaids/optool/docs/en/user_guide/msopprof_performance_data.md)。Task Duration、各核活动时间和应用端计时分开报告。

### 4. 第一块 950 的标定实验

先选定目标 SKU 和计时边界，为同一数据通路建立参照曲线。保留每次的输入规模、块大小、频率和分核，禁止把测得的最大值直接写成全卡物理上限。

| 实验 | 控制变量与扫参 | 用途 |
|---|---|---|
| 启动与小任务 | 同一调用方式，分别测最小有效 kernel、单行与少行。输出必须被实际消费 | 判断 decode 是否受固定延迟支配 |
| 搬运 | 选与目标相同的一读一写、两读一写或两读两写。覆盖目标长度、非对齐尾部和小段。逐步增加 AIV 数直到可用上限 | 按逻辑字节除以独立计时中位数求 B/μs，记录随规模的变化 |
| 缓存 | 同一地址重复使用和轮换大工作集分开跑。结合 Memory 与 L2Cache 验证命中差异 | 确定哪条参照曲线可用，避免将 L2 的吞吐算给主存 |
| 向量 | 在 UB 内做多条独立链，再让后一条依赖前一条。保持读写量和数据类型一致，核查编译结果 | 分辨发射吞吐与单链延迟，定位 Reduce、Cast、Exp 等指令成本 |
| 完整算子 | 同时跑现有强基线、当前方案及一种不同计算流。固定数值契约和布局 | 验证模型的瓶颈预测能否解释跨实现的耗时变化 |

目前支持 [FP32 搬运和向量加法的上板标定](bench/README.md)。用 `--calibration` 逐份传入同条件采集，自动匹配的流量参照要求至少两轮有效测量。保留每次原始批次，再用未参与标定的输入核查误差。若预测误差与目标降幅同量级，优先缩小模型误差。

## 如何判定与停止

令 T 为当前正确版本在指定环境下的总体中位耗时，T* 为同条件下合法实现可达到的最优中位耗时。若经过复核的下界 L 成立，且当前耗时的区间为 [Tₗ, Tᵤ]，则在区间覆盖的前提下有

$$
L \le T^* \le T,\qquad
\frac{T-T^*}{T} \le 1-\frac{L}{T} \le 1-\frac{L}{T_u}.
$$

**5% 是可接受的剩余耗时降幅，2% 是值得采纳一次改动的最小降幅。** 两个默认值是工程选择，分别用 `--gap` 和 `--min-gain` 调整。可以把业务预算换算成阈值。例如每步串行调用 100 次，当前每次 50 μs，每步节省至少 100 μs 才有意义，对应的最小降幅为 2%。若调用不在关键路径，先验证端到端收益。

1. 在独占或负载可控的同一设备上预热，固定输入、缓存政策和计时范围。每批返回一个独立的每次耗时，建议 20 批起。一次启动中的核、一次采集的重放和同一批里的循环不能当作独立样本。搜索完成后，用未参与筛选的批次确认。
2. 使用二项分布确定中位数的双侧次序统计区间。单个场景、无候选且 20 批时取排序后第 6 和第 15 个数。少于 12 批或不能满足覆盖率时不判断。CLI 对本次列出的所有主版本与配对试验区间做 Bonferroni 校正，总显著性水平 0.05。统计保证要求预先固定样本数和比较集合，无法消除温漂、系统偏差、反复筛选或错误的物理假设。
3. 当主版本或已确认的正确候选耗时区间整体低于 L，返回 MODEL_CONFLICT，先核查模型。区间跨 L 时返回 BOUND_OVERLAP。其余情况下，默认只有保守降幅上限 ≤5% 才返回 NEAR_BOUND。上限更大时返回 GAP_UNRESOLVED。没有严格下界时返回 NO_BOUND。
4. 对经验参照单列 R/T。若 R ≤ Tₗ 且 R/Tᵤ ≥ 95%，返回 NEAR_REFERENCE。实测整体快于参照时提示更新标定。经验结果不进入 L。
5. 对每个正确候选，在独立的随机 AB/BA 配对批次中计算每对的降幅 `(旧耗时 - 新耗时) / 旧耗时`。如果各组旧版计时区间没有公共交集，先查环境漂移。中位降幅区间下端超过 2% 时优先复验新版本。区间碰到门槛时复测。只有上端低于门槛，才能排除本候选有足够收益。精度失败的尝试不能计作搜索覆盖。

| 行动 | 触发和含义 |
|---|---|
| REJECT / COLLECT_EVIDENCE | 正确性失败直接淘汰。缺记录、上下文或样本时补采 |
| AUDIT_MODEL / REMEASURE | 下界与观测冲突或区间未能作出决策 |
| VALIDATE_CANDIDATE | 已有候选的可重复收益超过门槛，先回归全部关键场景 |
| STOP_NEAR_BOUND | 达到剩余降幅目标，没有更优或未决的已测候选，也没有登记的待验假设 |
| REPLAN | 3 个以上合格尝试都未达到收益门槛，覆盖方向仍有限，切换设计 |
| STOP_SEARCH | 算法、分块、流水三类均已独立验证，收益上限都低于门槛，并明确没有待验假设。只能说明本批搜索可停止 |
| CONTINUE / BUDGET_EXHAUSTED | 继续验证待验假设或按预算收工。预算状态不代表极限 |

多个场景按最弱证据判断，只有每个列出的实板场景都达标，`all_listed_cases_near_bound` 才为真。它只回答距离下界的问题。仍需逐例读取行动，不能跳过更优候选的复验。业务权重用于安排实验顺序，不能掩盖关键 decode 或 prefill 场景的缺口。

## 接入一次实板测量

1. 参考上述 JSON 在本地 `ascend950_agent/runs/` 下新建用例，设置 `origin=board`，先只填 `id`、`context`、可选的 `tensors`。上下文中的 shape 和 dtype 是字符串，允许描述多输入。填真实的设备、构建标识、golden 版本、输入集、布局、频率策略、计时范围、缓存条件以及可用 aiv 或 aic 核数。cache 支持 cold、warm、rotating、production 和 unknown。unknown 不允许达标。mode 支持 SIMD、SIMT、SIMD+SIMT、CUBE 和 MIX。
2. 在采集之前执行 `python -X utf8 ascend950_agent/judge.py case.json --context-id`。将输出的标识一同记入实验记录、`verification`、`timing`、每个 `resources[]` 和每条 `search.trials[]` 的 `context_id` 字段。标识由用例名、上下文和张量表生成，只检查关联一致性。改变输入、构建、硬件或协议后重新冻结，历史结果不可补签。
3. 填 `verification.passed`、`verification.record`、`timing.samples_us`、`timing.record`，如实声明独立性 `independent` 和留出验证 `holdout`。record 指向可回查的本地证据。不要把示例改名作为实测。只有历史 CSV 时直接走 `--profile`。
4. 可选的 `tensors` 按实际读写张量列出，每个条目表示一次必要逻辑读或写，`passes` 包含当前实现的重读或重写。只访问切片时列出切片，避免把完整的 embedding 表或稀疏输入都当作读取量。该层只计算逻辑字节。可选的 `vf` 按指令和类型汇总，提供 `context.mhz` 与每类总元素数 `elements`，可补 `max_core_elements`。
5. 每个资源条款明确 `soc`、`cache`、`scope`、`resource`、`unit`、`work`、`per_us` 和 `source`。work 与每微秒吞吐必须同单位。十进制 1 TB/s = 1,000,000 B/μs。经验模型可用 `logical_bytes`、`read` 或 `write` 引用逻辑量，方案模型还可以用 `plan_bytes`、`plan_read`、`plan_write`。严格下界必须填数值、`basis=physical`、`necessity`、`capacity`、`reviewer`。无法证明时留空资源列表。已有方案预测时间可用 `kind=plan`、`unit=us`、`work=预测微秒数`、`per_us=1` 接入。
6. 搜索证据可选，字段见 RMSNorm 示例。每个候选用唯一构建名，base 必须等于当前 build。只有在所有对照都采用同条件独立留出批次时才设 `paired_holdout=true`。记录 `pending` 中未检验的假设。采集不足时保留未决状态。
7. 新实板实验声明 `context.baseline_protocol="ordered-v1"`。在 `timing.ordered_baselines_us` 按执行顺序记录独立基线和所有配对中的基线，每个计时只记一次。评估器核对样本和重复次数。首尾四分之一的中位数之比（大值除以小值）超过 1.05 时先复测。分组比较仍单独执行。

在仓库根目录执行 `python -X utf8 -m unittest discover -s ascend950_agent/tests` 运行全部回归测试。
