# 从 Golden 到一次可复查的 RMSNorm 搜索

这个入口专门处理 950DT 的稠密 FP32 RMSNorm。输入为连续的 `x[rows,4096]` 和 `gamma[4096]`，只返回同形的 y。行数范围为 1 到 8192。默认目标是 4096 行。公式、样本生成器、容差和初始工作量都在 [golden.py](golden.py)。这个实现用预写的 Ascend C 模板实例化候选，不能直接接收任意 Python 算子。

```text
y = x * rsqrt(mean(x*x, axis=-1, keepdims=True) + 1e-6) * gamma
```

## 先看计划

在仓库根目录运行，使用 Python 3.10+ 和 NumPy。预览、结果复核和下文的 trace 解析都可离线执行。

```bash
python -m ascend950_agent.rmsnorm plan --rows 4096 --aiv 56
python -m unittest discover -s ascend950_agent/tests
```

设行数为 R，工作块数 B = min(R, 流可用 AIV)。单行 16 KiB。逻辑字节数为 (2R + 1) × 16 KiB。每块连续处理 ⌊R/B⌋ 或 ⌈R/B⌉ 行，最多相差一行。基线重复加载 gamma，GM → UB 计划读取 2R 行。复用后计划读取 R + B 行。所有版本都写回 R 行。缓存会改变实际主存流量。

| [内核](kernel.h) | gamma 加载 | 输入和输出缓冲数 | 累加链 | 每次搬运行数 |
|---|---|---:|---:|---:|
| v0 | 每行 | 1 | 1 | 1 |
| v1 | 每块 | 1 | 1 | 1 |
| v2 | 每块 | 2 | 1 | 1 |
| v3 | 每块 | 2 | 4 | 1 |
| v4 | 每块 | 2 | 4 | 2 |
| v5 | 每块 | 1 | 4 | 1 |
| v6 | 每块 | 1 | 4 | 2 |
| v7 | 每块 | 2 | 1 | 2 |
| v8 | 每块 | 1 | 1 | 2 |

核内保留整行，先求平方和，再从 UB 取 x 做归一化和缩放。两行方案在奇数行尾只处理最后一行。最大队列空间 144 KiB。前后两遍向量读取不会导致 x 重复从 GM 搬入。Gamma 有广播维度，这里不自动套用同形 Copy 或 Add 的标定结果。

## 验证设备代码

Linux 上加载包含 BiSheng、msOpProf 的 CANN 环境。下列命令会在新目录中编译单核仿真版本并保留原始输出。默认检查全部版本，可用 `--versions 0 1 2` 缩小范围。仿真使用 950DT_9574 型号，运行时间可能较长。

```bash
python3 -m ascend950_agent.rmsnorm simulate --out ascend950_agent/runs/sim-a
python3 -m ascend950_agent.rmsnorm trace ascend950_agent/runs/sim-a
```

[仿真入口](simulator.py)固定一块、三行，覆盖两行整块和一行尾块。读取各核 trace 的 MTE2/MTE3 搬运事件，根据 processed_bytes 验证字节数。RVECEX、RVECLD、RVECST 共享 PID 时按 instr_type 识别。先分别求出向量事件和搬运事件的时间并集，再计算两者的交集长度占搬运时间的比例。仿真不会产生可用于验收的实板 case。

## 运行实板搜索

先检查设备健康、独占情况及频率策略。确认仅目标设备 0 可见，将示例里的设备标签及频率策略换成现场值。程序不调整频率。使用新目录，已有目录不会被覆盖。

```bash
python3 -m ascend950_agent.rmsnorm collect --rows 4096 --device card-A --frequency default --out ascend950_agent/runs/rms-a
python3 -m ascend950_agent.rmsnorm replay ascend950_agent/runs/rms-a
python3 -m ascend950_agent.judge ascend950_agent/runs/rms-a/case.json --json
```

1. [采集器](board.py)编译一个可执行文件，用版本号选择内核。所有候选先检查 1 行、2 × 可用 AIV + 1 行和目标形状。输入包含随机行、全零、小量、尖峰、正负交替和与 epsilon 尺度相近的值，短用例只取前几种。用 FP64 Golden 逐元素检查，要求输出有限且绝对误差 ≤ 2e-6 + 1e-5 × |参考值|。精度失败中断本次实验。输出前后各有 256 B 哨兵，计时批次检查一个位置已改写。哨兵不覆盖所有越界读写、同步和竞态风险，发布前还需专项内存检测。
2. [搜索策略](policy.py)先比较 v0 和 v1，再在复用 gamma 的八种配置间切换。对有未试邻居的版本单独采集一次 msOpProf。按有效工作块的向量、标量和搬运平均时长确定下一项单变量改动顺序。向量时间长先改累加链，搬运时间长先改双缓冲，标量时间长先改每次搬运行数。各流水有重叠，排序只是实验优先级。当前版本周围已试完时回到有未试候选的最近版本。计时对照始终是当前保留版本，日志同时记录提出方案的版本和实际计时对照。只用 8 对随机交错的批次筛选，配对降幅中位数超过 2% 时更新保留版本。
3. 冻结胜出版本、其余全部八个对照、输入和留出顺序，复验精度。独立计时和每项配对确认默认各 40 批，使用 `--batches` 在采集前指定 20 到 128。每批固定地址预热 4 次，[同流 ACL 事件](runner.asc)计时 32 次启动。每组随机平衡 AB/BA。msOpProf 的 Task Duration 不参加计时。
4. 把留出数据送入[统一评估器](../evaluator.py)。只有单变量邻居计入方向覆盖。其余 control 仍能推翻筛选结论。基线按实际执行顺序比较首尾四分之一，漂移超 5% 时返回 REMEASURE。若计时稳定，候选收益区间下端超过 2% 时返回 VALIDATE_CANDIDATE，区间碰到门槛则复测。全部八个对照都未达到门槛且覆盖三类单变量改动时才可局部 STOP_SEARCH。若 v0 留下，只有复用权重这一个单变量邻居，仍需补实验。缺少严格物理下界时保持 NO_BOUND。

RMSNorm 和逐元素实板入口仅在直接运行设备程序、退出码为 1 且日志只有 ACL 507033 选卡失败时重试。最多重试两次，保留每次失败日志。已输出部分样本、编译或采集失败时直接退出。

若 [GM 到 UB 计数异常](../README.md#实板实验和离线回放)，新实验在 `selection.json` 中标记对应版本，按版本号遍历该版本的单变量邻居。仍须检查全部候选和独立计时。采集缺少必需列或工作块时无法重建完整记录，直接报错。

## 复查原始证据

- `manifest.json`、`hardware.json`、`plan.json` 记录构建、设备、协议和工作量。输入由 `--seed` 控制，默认 950。
- `single.json`、`tail.json`、`target.json`、`final.json` 记录逐元素比较结果。每次启动的日志保留原始批次事件毫秒数和完成标记。
- `profile-v*/` 保存四张原始 CSV 及启动信息。`selection.json` 保留搜索顺序，每个 `screen-*.json` 只参与筛选。
- `frozen.json` 在确认前生成。`holdout.json` 保存实际顺序及换算后的逐批微秒数。`case.json` 和 `judge.json` 是评估器输入和结论。`vs-original.json` 单列相对 v0 的描述性统计，正式判断使用评估器校正后的区间。
- [回放](replay.py)从 CSV、启动日志与验证记录重新计算选择、候选计时和判定，可以发现文件错配或数据缺失。回放依赖原始精度记录和兼容的 Python 环境，不能证明记录真实性。未通过编译、设备初始化、精度或采集检查时，保留诊断文件，禁止用模拟计时补齐。
