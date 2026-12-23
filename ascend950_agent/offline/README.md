# Ascend 950 离线设计 Agent

给定一份 Python Golden 和张量规格，生成计算图、数据缓冲预算、第一组实验及验证要求。满足代码生成条件时，还会写出可独立编译的 Ascend C 候选头文件。请在仓库根目录执行命令。只有显式运行 `offline.board --out` 才需要实板。

## 跑通一个例子

基本规划使用 Python 3.10+ 标准库。以下示例同时启用本机 CANNBot 脚本、g++ 和 NumPy。在没有这些工具的环境中去掉 `--cannbot --check-host` 仍可生成代码和设计。

```powershell
python -X utf8 -m ascend950_agent.offline doctor
$e = "ascend950_agent/examples/offline/fused"
$r = "ascend950_agent/runs/my-first-design"
python -X utf8 -m ascend950_agent.offline plan "$e.py" --spec "$e.json" --out $r --cannbot --check-host
python -X utf8 -m ascend950_agent.offline plan "$e.py" --spec "$e.json" --verify $r --cannbot --check-host
```

[这个 Golden](../examples/offline/fused.py) 的公式是 `(x + y) * z + x.square()`。三个输入各有 257 × 4096 个 FP32 元素。x 在计算图中被引用两次，在融合段内从同一个寄存器读取。计划总流量 16,842,752 B，包含三个输入和一个输出。示例使用 56 个 AIV 和 196,608 B 数据缓冲预算，都是可修改的场景假设。预算指扣除其他预留后的可用字节数。

- 先读 `design.md`。里面列出优先实验、反证条件、分块、读写与风险。
- 查看 `plan.json` 中的 graph、analysis、design、next、handoff。generated 按调用顺序记录参数、所需工作块数和头文件摘要。两个版本均用 generated_op 作为入口，请分别编译。
- 默认不覆盖已有目录。用同样的规格、源码、工具选项和历史输入运行 `--verify`，程序从头重新生成并逐字节核对文件。选中 `--check-host` 时只编译新生成的内容。输入、工具输出或历史建议改变可能导致复核不通过，应记录成新的实验。

## 逐元素实板实验和回放

在已授权、健康且空闲的 950 上加载 CANN，使用 Python 3.10+、NumPy、bisheng 和 msopprof。只让目标卡作为设备 0 可见。先核对规格中的 SoC、可用 AIV 和 UB 预算，把设备标签和频率策略替换成现场值。程序不修改频率。输出目录必须是新目录。

```bash
e=ascend950_agent/examples/offline/fused
r=ascend950_agent/runs/point-a
python3 -m ascend950_agent.offline.board "$e.py" --spec "$e.json" --device card-A --frequency default --out "$r"
python3 -m ascend950_agent.offline.board "$e.py" --spec "$e.json" --replay "$r"
```

1. [实板入口](board.py)只编译从静态图重新生成的代码。沿用下表代码生成限制，最多验算 2²⁴ 个元素。对预算允许的单缓冲、双缓冲方案使用相同输入和分块。用 NumPy 逐节点计算 FP32 参考值，逐元素要求绝对误差不超过 `2e-6 + 1e-5 × abs(reference)`。这项检查不能排除解析器与生成器共有的语义错误。
2. 每个版本单独采集一次 msOpProf，校验入口名称、块数和输出。独立计时在固定地址预热 4 次，事件计时 32 次取均值。默认 64 批独立基线，有双缓冲时另做 64 对随机 AB/BA。可提前指定 `--batches 20..128` 和 `--seed`。以配对降幅的区间判断是否超过 2%。若要求复测，保留原目录并在新目录增加批次。不要挑选最快一轮或混合不同场景。
3. 第二条命令可在本地离线执行。它重新生成源码、输入和采样顺序，核对设备日志、验收摘要和每个版本的 CSV，再从 `holdout.log` 重算 `case.json` 与 `judge.json`。回放不重新执行设备二进制，原始输出张量也未归档。它检查记录的一致性，无法证明来源真实。
4. 用 `offline profile` 比较 `$r/profile-v0`、`$r/profile-v1`，可加 `--cannbot` 交叉核对。用 `offline plan` 时同时传入 `--profile "$r/profile-v1" --binding "$r/profile-v1/binding.json"`，让下一轮设计使用绑定的采集数据。只有单缓冲时使用 v0。

实板采集和回放会对生成内核的 [GM 到 UB 计数异常](../README.md#实板实验和离线回放)发出警告。带绑定的 plan 会保留该采集供复查，设置 `profile_linked=false` 并忽略其优化建议。单独使用 profile 时缺少 Golden 和形状，无法做这项检查。

## 使用自己的 Golden

按[示例规格](../examples/offline/fused.json)声明算子名、输入形状和类型、目标 SKU，函数默认名为 golden，可用 `function` 字段更换。输入按函数签名绑定，视为相互独立、连续的 ND 张量，仅接受正整数维度。当前目标语言为 Ascend C。

| 阶段 | 覆盖和边界 |
|---|---|
| [Golden 分析](graph.py) | 静态读取单个函数、局部赋值、数值默认参数和张量返回值，禁止执行用户源码。支持常见 torch 与 NumPy 风格的逐元素算术、广播、平方、exp、sqrt、rsqrt、sinh、部分 cast、sum、mean、amax、softmax 与矩阵乘法。支持 FP16、BF16、FP32 子集。动态分支、循环、动态轴、原地修改或未知调用会报错。 |
| [设计](design.py) | 普通同形逐元素按 64 元素一组划分。二维末轴归约与常见广播按行划分。均分后把余量分给前几个工作块。先按每个槽内最大张量的对齐字节数计费，再为第二套输入输出队列单独收费。二分搜索各方案容量，首轮固定共同可用的 tile 大小。 |
| [代码生成](emit.py) | 仅同形连续 FP32、1 到 4 个有效输入、1 个输出、1 到 8 步 add、mul、square，元素数小于 2³⁰ 且是 64 的倍数。其余已分析算子只交付设计或需核实的问题。 |
| [主机校验](host.py) | `--check-host` 使用 g++ 编译生成的头文件和同步 CPU 模拟桩。NumPy 独立解释同一计算图，按确定性输入逐元素比较，检查输出保护区。适用于不超过 2²⁴ 个元素的样例。不能发现所有解析错误、真实并行竞态或设备侧编译问题。 |
| 评审 | 保留 `eligible_near_bound=false`。设备可用后须另行确认精度、内存安全和独立计时，再由 [judge](../README.md) 判断收益。 |

形状、精度与 API 约束优先。若缺少 AIV 或预算，状态为 NEEDS_BUDGET。单个工作单位都放不下时为 REPLAN_SPLIT。跨行依赖、复杂组合和 Cube 模型缺失时为 NEEDS_DESIGN。PROVISIONAL 只说明在当前数据槽预算下可以继续验证。归约临时区、非对齐搬运、寄存器压力、同步和 API 支持仍需核实。

可替换示例名重跑 `plan`，以下例子去掉 `--check-host`。

| 示例 | 重点 |
|---|---|
| [rmsnorm](../examples/offline/rmsnorm.py) | 检查 gamma 复用和归约轴。这里按中间值物化做保守规划。完整九版本使用[专用 RMSNorm 入口](../rmsnorm/README.md)。 |
| [softmax](../examples/offline/softmax.py) | 从依赖关系识别稳定 Softmax，使用非对齐列宽测试尾块。 |
| [sinh](../examples/offline/sinh.py) | 保留原始数学语义，避免未经验证的指数差改写在零附近产生消差。 |
| [matmul](../examples/offline/matmul.py) | 推导收缩维度和乘加次数。缺少 Cube 各级预算时只给约束，不生成向量切分。 |

## CANNBot 如何接入

`doctor` 检查技能、脚本与角色文件是否可见，不启动调优工作流。默认在用户目录下的 `.cannbot/codex-workbench/.agents/skills` 查找技能。可以用 `--skills-dir` 指定另一份可信安装目录。路径只能由命令行提供，不能由 Golden 或规格指定。所需脚本缺失或工具输出不一致时显式报错。

1. `plan --cannbot` 对可按向量工作单位建模的图，调用 ops-design-paradigms 的 design_evidence.py，使用本次计算图构造未融合生存期和实际配槽请求，随后调用其 --verify 入口复算。完整输入输出保存在 `buffers.md`。I/O 单独保留，纯逐元素代码生成路径只消除寄存器中间量，其他路径按显式物化估计。配槽存在警告或下界复核未完成时保持 REVIEW_ALLOCATION。未启用工具时每个物化节点单独分槽。
2. `profile --cannbot` 通过 ops-profiling-report 的 inspect 工具交叉核对单次任务名、启动次数与 Task Duration。任何历史对比都只产生诊断。
3. [本地技能](../../.agents/skills/ascend950-perf-judge/SKILL.md)参考分析、设计、开发和评审分工。离线入口不会调度需要设备与完整任务状态的 CANNBot 性能优化角色。安装脚本与知识资料不随本项目复制。

## 复盘已有采集

```powershell
$d = "1216didi_tilelang_training/assets/data"
$a = (Get-Item "$d/prompt_logprobs_pure_simd_trace/OPPROF_*").FullName
$b = (Get-Item "$d/prompt_logprobs_hybrid_trace/OPPROF_*").FullName
python -X utf8 -m ascend950_agent.offline profile $a $b --cannbot
```

[诊断器](profiling.py)只对有效分块完整的字段做汇总。两份采集按后者减前者，缺项留空。工作块耗时最大值超过均值 1.3 倍时提示核查负载。两侧主存读取计数相差超过较大值的 10% 时优先验证读取策略。这两条是实验排序启发式，不能据此判断饱和或性能达标。

要把单次采集附到规划上，为 plan 增加 `--profile <目录>`。默认只作旁证。采集程序需在启动前记录相同的 scenario_id、build、kernel、blocks，采集后补充 csv_sha256（文件名到 SHA-256 的映射，可通过 profile 输出核对）。将这五项写入 JSON 并通过 `--binding` 传入，匹配后才允许改变实验优先级。无法回溯来源时不要补签。标识校验不证明外部记录真实。

## 保存与复用实验经验

```powershell
python -X utf8 -m ascend950_agent.offline remember <原始实板用例.json> --memory ascend950_agent/runs/notes --family reduction --build <候选构建标识> --change "改为按块复用权重" --hypothesis "减少广播重读"
```

用真实文件和构建标识替换占位符。使用 plan 时传同一个 `--memory` 目录。[经验模块](memory.py)重新运行当前评估器，要求实板来源、证据绑定、独立配对、精度通过、无基线漂移，仅保存单方向且结论明确的 BETTER 或 BELOW_TARGET 记录。相同实验重复导入不增加权重。注释请先脱敏。

检索按 SKU、类型、布局、执行模式和算子族筛选。算子名、主形状和完整输入输出签名一致时，历史成功方向才可能优先排序。同类异形状或其他算子只作参考。历史记录不提供当前耗时、物理下界或停止条件。
