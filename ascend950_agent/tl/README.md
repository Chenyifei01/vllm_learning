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

两类最多 2²⁴ 个输出元素。均匀整除分块不丢弃尾部，某些质数形状的并行度可能很低。流水条件或数据缓冲预算不满足时排除相应组合。静态解析不执行传入的 Python，也不编译用户目录里保存的头文件或候选。未支持的图可走[离线分析](../offline/README.md)，无法据此承诺生成或验证该算子。当前入口不接受任意外部 TileLang 工程。

## 实板运行

在一张健康、空闲的 950 上加载 CANN。使用带 `tilelang.ascend.language`、SimdVF、SimtVF 的 TileLang Ascend 发行版、匹配的 torch 与 torch_npu、NumPy，并确保 asys、bisheng、msopprof 和 PTO 的 ptoas 在 PATH。程序要求 asys 只报告一个 3510 目标，并与运行时完整型号、规格和 AIV 数交叉核对。当前实测为 950DT 和 PTO，其他环境仍需单独验证。启动前设置后端，生成的源码不绑定后端。

```bash
export TILELANG_DEFAULT_TARGET=pto
python -B -m ascend950_agent.tl doctor
e=ascend950_agent/examples/offline/fused
r=ascend950_agent/runs/tl-fused
python -B -m ascend950_agent.tl run "$e.py" --spec "$e.json" --device card-A --frequency default --out "$r" --seed 950 --repeat-seed 2027 --batches 48
python -B -m ascend950_agent.tl replay "$r/seed-950"
python -B -m ascend950_agent.tl compare "$r/seed-950" "$r/seed-2027"
```

`--device` 是匿名标签，`--frequency` 是实际频率策略的记录。程序使用唯一可见设备 0，不改频率。省略 `--repeat-seed` 时直接向 `$r` 写一轮结果。多种子模式逐个运行，保留全部记录和 `comparison.json`。每个种子另用其后继种子复验，默认 40 批，允许 20 至 128 批。默认最多两轮确认，`--rounds` 可选 1 至 3。

## 调试和交付

只使用包含 `verified.json` 且回放通过的目录。打开 `report.md` 查看每项配对及异常。收敛版本写到 `selected/`，仍需复测、补实验或改设计时写到 `candidate/`。两个目录都带 `solution.py` 和 `test_solution.py`。在相同环境中可运行 `python "$r/seed-950/selected/test_solution.py"`。用 Python 导入相应目录下的 `solution` 并调用 `solution.run(*inputs)`，输入须与原签名的形状、顺序和 dtype 一致。当前为前向推理，首次调用编译，后续复用。

```bash
python -B -m ascend950_agent.tl debug "$r/seed-950/tune.log" --stage compile
```

- [诊断](debug.py)只输出分类和检查步骤，原始日志留在本地。运行失败先看 `failure.json` 和对应日志。设备故障、越界或基线不正确终止实验。直接检测到尚未编译和启动时的特定选卡错误，最多重试两次。已采样时禁止自动丢弃后重跑。
- 已识别的非基线 UB、流水、降级编译失败可隔离，保留诊断并试其他版本。比较按 `2e-6 + 1e-5 × abs(reference)` 逐点检查，`checks.json` 记录首错坐标、最大误差和非有限数。精度失败不能进入计时。数据保护区和只读输入复查不能代替专门的内存检查。
- [回放](replay.py)无需 NPU。它重新生成代码与输入，核对源码、生成产物摘要、采集 CSV、全量验证记录、计时顺序和样本摘要，重算筛选与留出决策。不会执行目录中的 Python。它无法鉴别伪造的原始记录。不同平台数学库若导致参考摘要不一致，应在原环境复核。
- 可用 `python -m ascend950_agent.offline profile <profile-v0目录> <另一版本目录> --cannbot` 在本地交叉核对任务名和时长。日志、采集和构建元数据可能包含本机路径及版本信息，请保留在 runs 目录。

## 怎样解读优化结果

1. 单独采集基线和最后保留的版本。以完整 kernel 名、Block Dim、生成码、后端、输入和输出绑定到同一实验。基线流水信号决定单变量候选顺序，GM 到 UB 合计低于已知计划读取量一半时忽略该建议。采集只用于诊断。
2. 每个通过精度的版本都要验证 NPU 图回放。每图 32 次启动，每批预热 3 次图回放，再用同流事件计时 1 次回放并除以 32。该协议不含编译、主机装载、输入拷贝和 Python 单次调用开销。不要与独立 ACL 启动或框架端到端时延直接比较。
3. 筛选只用 8 对随机 AB/BA。配对降幅中位数超过 2% 才更新保留版本。另行冻结确认顺序，独立测量基线并与所有通过验证的对照配对。按候选数和预设最大轮数校正区间。发现更优版本则换版复验，区间未决或漂移时在预算内增加批次。不会把多轮原始样本拼成单次验收。
4. `compare` 单列实际配对中位数领先的版本和按阈值保留的版本。构建、设备或协议不同则拒绝合并。同一保留版本跨轮独立中位数相差超过 5%、版本不一致或有未收敛实验时，保持复测或继续搜索。2% 和 5% 均为可解释的工程判据。即使全部通过，`STOP_SEARCH` 只覆盖本轮候选集合，`NO_BOUND` 表示缺少物理下界。
