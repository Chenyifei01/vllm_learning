# 单头 FlashAttention 前向

[示例 Golden](../examples/offline/attention.py)计算 `softmax((Q @ K.T) * scale, dim=-1) @ V`。输入是连续 FP16 的 Q[M,128]、K[N,128] 和 V[N,128]，输出是 FP32 的 O[M,128]。示例 M=3584、N=512，在每个查询块上需要合并 4 或 8 个 KV 块。

## 用自己的规格运行

在仓库根目录执行。离线规划只需 Python，回放还需 NumPy。实板步骤使用已配置的 TileLang Ascend、PTO、PyTorch、torch_npu 和 msOpProf，按[运行说明](README.md)核对单卡环境与可用核数。

```bash
e=ascend950_agent/examples/offline/attention
r=ascend950_agent/runs/attention
python -B -m ascend950_agent.tl plan "$e.py" --spec "$e.json" --out "$r-plan"
python -B -m ascend950_agent.tl routes "$r-plan/v0.py"
export TILELANG_DEFAULT_TARGET=pto
python -B -m ascend950_agent.tl doctor
python -B -m ascend950_agent.tl run "$e.py" --spec "$e.json" --out "$r" \
  --device card-A --frequency default --seed 950 --repeat-seed 2027 --batches 48 --rounds 3
python -B -m ascend950_agent.tl replay "$r/seed-950"
python -B -m ascend950_agent.tl compare "$r/seed-950" "$r/seed-2027"
python -B -m ascend950_agent.tl frontier "$r/seed-950" "$r/seed-2027" --verify "$r/frontier"
```

每次使用新目录。按实际环境填写设备标签与频率策略。先看[联合复核](Frontier.md)生成的 `frontier/report.md`，再查 `comparison.json` 与各轮的 `report.md`。通过独立 PyTorch 测试后有 `verified.json`，已完成搜索的版本在 `selected/solution.py`，可调用 `run(q, k, v)`。未收敛的实验保留在 `candidate/`。

[图匹配](attention_contract.py)核对参数顺序、转置轴、FP32 转换、乘法、归一化轴和唯一输出。M、N 必须是 128 的正整数倍，M ≤ 16384，N ≤ 4096，M×N ≤ 2²⁴。scale 支持字面量 `0.08838834764831845`、`0.08838834764831843` 或 `0.125`。目标需要一组 AIC 对两个 AIV，UB 预算按单个 AIV 填写。批量、多头、掩码、变长尾块、dropout 和反向传播均未覆盖。通用离线规划遇到转置会提示单独设计。

## 在线更新与片上交接

[代码生成器](attention.py)让每组常驻 128 行 Q，两个 AIV 各处理 64 行。每个查询块独立初始化行最大值 m、分母 l 和未归一化输出 A。对每个 KV 块依次执行以下计算。

1. Cube 计算 QKᵀ，FP32 结果经 L0C → UB 交给 Vector。令 S 为乘以 scale 后的分数。
2. Vector 更新 `m_new = max(m, rowmax(S))`，计算 `alpha = exp(m - m_new)` 和 `P = exp(S - m_new)`。用 FP32 更新 `l = alpha * l + rowsum(P)`。
3. P 转 FP16 经 UB → L1，Cube 计算 PV，FP32 部分积经 L0C → UB 交给 Vector。
4. Vector 更新 `A = alpha * A + PV`，保存 m_new。全部块完成后写出 `A / l`。

分母在 P 转 FP16 之前求和。每行最大值上升时，分母和旧输出都要乘同一个 alpha。测试包含全等行、后续块最大值上升、首尾并列峰值和随机输入。[参考实现](attention_contract.py)按查询行分批，在全部 N 个键上计算 FP64 参考并转 FP32，使用固定的有界数据与可复算的指数表。导出测试另用 CPU PyTorch FP64 在完整键轴上计算。逐点验收采用工程容差 `5e-4 + 2e-3 × |参考值|`，参考值接近零时应结合绝对误差看相对误差。该阈值只对已测输入提供证据。

## 调优结果怎样判断

|阶段|变化|可核对的文件|
|---|---|---|
|初始设计|固定 128 行查询，KV 宽 128 或 64，串行或请求双级流水。迭代数不足或 UB 超预算时排除相应组合。|plan.json、design.md|
|基线采集后|按 MIX 计数排序，分别用减法加指数或融合指数差，最多 8 个候选。|profile-v0、refinement.json|
|探索选型后|采集探索保留版本，保留全部对照并追加按行预求倒数再乘的实现，最多 16 个候选。|explore/result.json、feedback.json|
|独立确认|核对两组输入、图回放、只读输入和输出保护区，用独立随机配对计时判断收益与漂移。|checks.json、confirm-*.json、report.md|

双级实现给 K、V、QK、分数和行修正系数指定双缓冲。128 宽时每个 AIV 的显式 UB 数据预算为 148480 B，每组 L1 和 L0C 各为 196608 B。预算不含编译器临时空间。检查流水效果需看实际编译和计时。比较单一因素时核对其余设置，多个参数一起变化只作为组合对照。

以 KV 块宽 W 计算，一次完整启动的逻辑 GM 输入为 `2 × 128 × (M + 2 × M/128 × N)` 字节，输出为 `4 × M × 128` 字节。Q 读一次，每个查询块重新读 K、V。L0C → UB 的逻辑量为 `4 × M × (N + 128 × N/W)` 字节，UB → L1 为 `2 × M × N` 字节。双 AIV 分区和流水级数不应再乘到这些合计量上。源码未分配 M×N 的 GM 中间矩阵。

[生成代码检查](pto_routes.py)在每个版本的 PTO 中核对两处矩阵乘、两处 L0C → UB、双 AIV 的 UB → L1 和最终写回，以及跨核同步调用。静态调用点无法证明运行时同步顺序或流水重叠。未对该算子做经 GM 的等价对照，不能把相对 v0 的整体降幅归因于直通。

### 继续验证行修正系数

先看分数的 `fused` 单项对照。跨种子稳定收敛到 `SEARCH_ONLY` 或 `GAP_UNRESOLVED`，且各轮保留版本都启用了分数融合、采集无异常、配对降幅区间下限为正时，`frontier` 生成 `next-spec.json`。其中 `experiment` 为 `attention_alpha`。

后续搜索保留常规候选，给使用融合指数差计算分数的版本追加 `alpha_fused=true` 对照。唯一变化是行修正系数由先减后取指数改为 `S.vexpdif(old, maximum, mask)`。分块、流水、分数处理和归一化方式逐项匹配。完整搜索空间由 16 个扩大到 24 个，形状或预算可能减少可用组合。新增候选仍需通过精度、生成代码和独立计时验证。

下面的命令沿用上文的 Golden 和规格。`--follow-up` 要求两个种子，符合条件时另开 `follow-up/`，最多追加一次双种子搜索。`--fine` 对两次搜索都生效，初筛仍用 2%，独立确认换版门槛为 0.5%。

```bash
r=ascend950_agent/runs/attention-fine
python -B -m ascend950_agent.tl run "$e.py" --spec "$e.json" --out "$r" \
  --device card-A --frequency default --seed 950 --repeat-seed 2027 \
  --batches 48 --rounds 3 --fine --follow-up
```

追加成功后，先读 `$r/selection/report.md` 和 `selection.json`。后续搜索与原搜索候选数不同，用[选型复核](selection.py)检查两轮的种子、场景、原候选源码与构建、设备和计时条件。以下命令离线核对自动生成的选型记录，改用 `--out` 加新目录可以另存结果。

```bash
python -B -m ascend950_agent.tl select \
  --parent "$r/seed-950" "$r/seed-2027" \
  --child "$r/follow-up/seed-950" "$r/follow-up/seed-2027" \
  --verify "$r/selection"
```

只使用后续实验内重新测量的原版和新版配对计算降幅。查看 `decision` 和 `selected_version`，原搜索的文件保留不变。
`selection/selected/` 提供两个种子共同验收的 `solution.py` 和 `test_solution.py`。只有 `ADOPT` 会交付后续版本，其他结论均保留原版。文件摘要见 `selection.json` 的 `files_sha256`，`--verify` 会逐字节复核交付物。

| 选型 | 行动 |
|---|---|
| `ADOPT` | 后续选型稳定、采集正常，且只改变 `alpha_fused`。两个种子的降幅区间下限都严格超过换版门槛，可采用后续版本。 |
| `KEEP` | 两个种子均再次选择原版，或单项对照的区间上限均未超过门槛。继续使用原版。 |
| `REVIEW` | 仍有不稳定、缺少单项对照、采集异常或收益未确认等问题。暂时保留原版，按报告复核。 |

### 当采集与静态路径不一致

[采集检查](mix_profile.py)按分块核对一个 cube0 和两个 vector。若 L0C → GM 非零，MatMul 系列仍按原规则拦截。注意力只允许对满足以下条件的额外读写做独立复核。

- 同一次启动必须有写回为零的 AIC 可作参照。各 AIC 在扣除配对读写后，GM → L1 读数必须一致，且位于等分计划的 100% 到 102% 内。2% 是本实现的诊断阈值。
- 涉及的 AIC 每个只允许多读、多写各 128 B。每个 AIC 的主存读、写列分别须与 GM → L1、L0C → GM 完全对应。更大或不配对的计数继续拦截。
- [复采与回放](pipeline.py)要求持续出现的额外读写在相邻两次合格采集中落在相同分块，且两份 Memory 表不能相同。报告保留实际非零读数，来源未明。该检查只允许继续验证性能，无法证明 GM 零写回。

每个 MIX 采集点含首次在内最多采集 4 次。出现异常时依次存档到 `profile-vN-first/`、`profile-vN-attempt-2/`、`profile-vN-attempt-3/`，最新一次保留在 `profile-vN/`。达到上限仍异常则停止，该种子目录的 `failure.json` 会记录 `MIX_PROFILE` 和各次诊断文件的位置与摘要。补采仅针对 msOpProf，保留已测图计时批次。

计时口径为预热后的 NPU 图回放，按每图 32 次启动折算。msOpProf 用于诊断。即使不同种子都得到 `STOP_SEARCH`，结论也仅适用于当前输入、设备、热态协议与候选集合。`NO_BOUND` 表示尚无可验证的物理下界。

## 950DT 实测示例

示例规格使用 28 个 AIC 和 56 个 AIV。16 个版本均通过输入、精度及图回放检查。两次完整实验均选择 v13，即 128 宽 KV、请求双级流水、融合指数差和倒数乘法。两次独立导出测试也通过了 PyTorch FP64 对照。

|种子|v13 独立中位数 μs|v0 配对中位数 μs|相对 v0 的逐对时延降幅中位数|v13 最大绝对误差|
|---|---:|---:|---:|---:|
|950|8.2648|13.0173|36.51%|1.3225×10⁻⁵|
|2027|8.2634|13.0251|36.56%|1.1755×10⁻⁵|

每个对照独立确认 48 对。v0 也使用片上直通。与 v13 只相差流水配置的 v12 相比，v13 的逐对时延降幅中位数分别为 29.92% 和 30.00%。同样比较 v5 的直接除法，降幅为 9.78% 和 9.61%。各项对照的收益不能相加。

v5 和 v13 均有 6 个 AIC 各出现 128 B 配对读写。表格只列完整验收的两轮。另一次种子 2027 的尝试在最终采集时出现矛盾计数，补采后仍缺少两份一致的证据，已保留失败记录并从头重跑。没有合并不同实验的计时样本。

### 行修正系数的精调验证

升级 TileLang 后用同一示例重新搜索。两个新种子在 16 个候选中都选出 v13，独立中位数为 8.2659 和 8.2365 μs。分数融合的单项对照满足跟进条件。后续实验按新规格重测 24 个候选，每个对照独立确认 64 对，确认预算为三轮。下表的降幅均来自后续实验最后一轮的同批配对。

|种子|v21 独立中位数 μs|相对 v13 的时延降幅|校正区间|相对 v0 的时延降幅|v21 最大绝对误差|
|---|---:|---:|---:|---:|---:|
|31415|8.1863|0.661%|0.582% – 0.759%|37.02%|1.1633×10⁻⁵ 以下|
|92653|8.1811|0.689%|0.631% – 0.784%|37.07%|1.2290×10⁻⁵ 以下|

两轮均由 v13 提出换版，再以 v21 为基线独立复验。24 个候选均通过精度检查，v21 也通过独立 PyTorch 测试。两组降幅下界均超过 0.5%，选型结论为 `ADOPT`。这里的单项变化为 `alpha_fused`，v0 到 v21 还包含流水、分数融合和归一化的变化。

原搜索有三次未完成的种子实验，出现零流水、搬运量异常或相邻两份采集无法共同确认的额外读写。复跑时保留已通过验收的种子，仅按相同场景、构建和协议复核完整记录。v21 仍有 6 个 AIC 各出现 128 B 配对读写，来源未明。联合结论为 `SEARCH_ONLY`。若要证明剩余时延降幅不超过 5%，共用的物理下界至少需达到 7.78115 μs。本次未提供这种下界。
