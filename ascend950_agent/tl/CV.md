# 在 Ascend 950 上验证 Cube 与 Vector 直通

[生成器](cv.py)支持两种固定形状的矩阵融合。每个 MIX 工作组含一个 AIC 和两个 AIV。两路 AIV 按 M 维各处理半个 tile。输入是连续 FP16 矩阵 X[M,K] 和 W[K,N]，按 Golden 的显式转换做 FP32 累加，输出为连续 FP32 矩阵。

| Golden | 数据通路 |
|---|---|
| [MatMul + ReLU](../examples/offline/matmul_relu.py) | 两个输入读入 L1。Cube 计算后从 L0C 经 FixPipe 向两路 UB 传递结果，Vector 做 ReLU 并写回 GM。 |
| [ReLU + MatMul + ReLU](../examples/offline/relu_matmul_relu.py) | X 先读到两个 AIV 各自的 UB，按 FP16 做 ReLU。两半结果按分区写入 L1，随后执行同样的 Cube → Vector 流程。 |

## 生成与测量

先按[运行要求](README.md#实板运行)加载 950DT 的 PTO 环境，确认设备空闲。样例规格中的核数和 UB 预算需与目标一致。换用另一种 Golden 时使用另一个新目录。

```bash
export TILELANG_DEFAULT_TARGET=pto
python -B -m ascend950_agent.tl doctor
e=ascend950_agent/examples/offline/relu_matmul_relu
r=ascend950_agent/runs/mixed
python -B -m ascend950_agent.tl plan "$e.py" --spec "$e.json" --out "$r-design"
python -B -m ascend950_agent.tl routes "$r-design/v0.py"
python -B -m ascend950_agent.tl run "$e.py" --spec "$e.json" --out "$r" --device card-A --frequency default --seed 950 --repeat-seed 2027 --batches 48 --rounds 3
python -B -m ascend950_agent.tl compare "$r/seed-950" "$r/seed-2027"
```

- [图匹配](cv_contract.py)要求 M、N 为 64 的正整数倍，K 为 16 的正整数倍且不超过 256。带前置 ReLU 时固定 K=128。单个张量至多 2²⁴ 个元素，MKN 至多 2³⁰。两种图均要求显式 FP32 转换后再做矩阵乘。输入和输出均按前向推理验证。
- 当前 PTO 的 L1 GEMM 使用 NT 布局，W 从 GM 读入 L1 时转置，计算时指定 `transpose_B=True`，用户传入的 W 仍是 [K,N]。当前 M 分区按已验证的源步长条件尝试 64×64、128×64 和 128×128。编译器负责插入同步和处理 UB 到 L1 的布局转换。静态预算覆盖声明的数据缓冲，额外临时空间仍需看编译结果。
- 先比较初始分块、串行和两级流水。有效 MIX 采集决定优先验证的方向，并触发左右输入驻留 L1 的可行对照。再根据探索优选的分块和二次采集尝试双倍逻辑块。整除、迭代次数或 UB 不满足的组合跳过。所有候选均走片上路径，最多 24 个。最终筛选和独立确认重新计时。
- 计时前用两组分母为 128 的二进制小数，含零、符号抵消、末元素贡献等情形。FP32 可精确表示每个部分和，与主机 FP64 对照须逐点相等。交付脚本另测随机 FP16 输入，以 `γK × (abs(A) @ abs(W))` 为逐点误差限，`γK = K × 2⁻²⁴ / (1 − K × 2⁻²⁴)`。A 为实际进入矩阵乘的左输入。该检查针对这里的有限数值范围。

## 如何核实直通

1. [源码分析](routes.py)的 `routes` 命令只读 AST。它依据分配位置、切片和别名识别端点。相同的 `T.dual_copy` 也能执行 GM → UB 或 UB → GM。未解析的宏参数记为 unknown。调用点数不含循环次数。双 AIV 分担读写的完整 tile 只计一次。
2. [PTO 检查](pto_routes.py)核对目标函数、Cube/Vector 分区、`mte_l0c_ub` 的 M 分区与 NZ 到 ND 布局、`mte_ub_l1`、最终写回以及跨核 set/wait 调用。主实验禁止 L0C → GM 中转。回放重新解析 `lowered-vN.txt` 并核对构建摘要。这能证明生成代码包含相应调用，无法单凭出现了同步调用就证明执行顺序完全正确。
3. [MIX 解析](mix_profile.py)要求每个逻辑块的 cube0、vector0、vector1 各一条。按角色汇总有效耗时及 GM → L1 等计数。UB → GM 等可选字段全为 NA 时保留未知。缺行、重复行、异常流量或意外 L0C → GM 写回会阻止用该次数据指导调优。每个 MIX 采集点含首次最多采集 4 次，逐次归档异常记录，达到上限仍异常则终止。FixPipe 或 MTE3 变忙本身不能确定源和目的地。流水重叠与未覆盖时长的解释见[联合复核说明](Frontier.md)。

## 单独量化一条片上通路的影响

`run` 中相对 v0 的降幅反映分块、流水和复用等整体变化。要单独测量搬运路径，在同一台机器上对已经通过验收的每个种子执行[直通对照](bridge.py)。

```bash
for seed in 950 2027; do
  python -B -m ascend950_agent.tl bridge "$r/seed-$seed" --out "$r/link-$seed"
  python -B -m ascend950_agent.tl bridge "$r/seed-$seed" --replay "$r/link-$seed"
done
python -B -m ascend950_agent.tl bridge-compare --pair "$r/seed-950" "$r/link-950" --pair "$r/seed-2027" "$r/link-2027"
```

固定最大的可用初始 tile、单级流水、无跨 tile 常驻，每个逻辑块只处理一个输出 tile，最多 1024 块。避免循环跨步复用工作区同步标志。所有分支都在一次 MIX 启动内完成，独立核对生成代码和 GM 中间量。比较两个方向时每次只替换一条路径。

| `via_gm` | 直通 | GM 对照 |
|---|---|---|
| `cv` | L0C → UB | L0C → GM → UB，预分配 FP32 中间矩阵 |
| `vc` | UB → L1 | UB → GM → L1，每个输出块预分配独立 FP16 区域，仅带前置 ReLU 时可用 |

所有图先各预热 128 次回放，再按原实验批次进行随机 AB/BA 配对，每个样本预热 3 次图回放，测量 32 次启动的平均耗时。降幅为逐对 `1 − 直通耗时 / GM 中转耗时` 的中位数。包含布局和同步方式变化的成本。额外读写为逻辑字节量，缓存可能改变 HBM 流量。

跨轮核对要求构建、设备、形状和协议相同。少于两个不同种子、直通或中转中位数跨轮相差超过 5%、轮内首尾漂移时标记 `REMEASURE`。否则全部区间下界为正才给出 `DIRECT`，全部上界为负才给出 `GM`，其余为 `INCONCLUSIVE`。区间对同轮比较的方向数量作校正。该对照不参与主实验选型，也不能用来证明物理上限。
