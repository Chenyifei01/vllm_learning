# Ascend 950 微基准

从仓库根目录执行。Python 3.10+ 可离线预览、回放和比较。上板采集需要加载 CANN 环境的 Linux 主机、BiSheng 和已授权的空闲设备。所有硬件记录放在本地 `ascend950_agent/runs/`，采集命令不覆盖已有文件。

## 先试离线流程

```bash
python -m ascend950_agent.calibrate plan --aiv 56
python -m ascend950_agent.calibrate demo --out ascend950_agent/runs/demo.json
python -m ascend950_agent.judge ascend950_agent/examples/transfer_demo.json --calibration ascend950_agent/runs/demo.json
```

模拟例应得到 NO_BOUND、NEAR_REFERENCE 和 CONTINUE。目标接近经验参照，仍缺物理下界。模拟结果不可用于实板验收。

## 实板流程

先用平台工具核对设备占用、健康、可用资源和频率。程序只访问当前可见的设备 0，[运行时型号查询](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/runtimeapi/aclcppdevg_03_0048.html)在多设备时固定返回设备 0。下面假定一块 950DT，采用默认频率策略。把设备标签、策略、子型号改成现场值。程序读取运行时型号、架构和[流可用 AIV 数](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1946.html)，不改变设备时钟。设备标签及频率策略由采集者声明，无法证明时钟始终恒定。

```bash
python3 -m ascend950_agent.calibrate collect --soc Ascend950DT --device card-A --frequency default --out ascend950_agent/runs/a.json
python3 -m ascend950_agent.calibrate collect --soc Ascend950DT --device card-A --frequency default --out ascend950_agent/runs/b.json
python3 -m ascend950_agent.calibrate report ascend950_agent/runs/a.json
python3 -m ascend950_agent.calibrate report ascend950_agent/runs/a.json ascend950_agent/runs/b.json
```

每轮独立编译和采集。保留源文件与二进制摘要、时间、硬件、协议、输出验证状态、VF 循环核查结果和逐批毫秒数。用 `--json` 取得机器可读的统计。原文件保留在 `--out` 指定位置。显式的 `collect` 失败会返回非零，程序不会用模拟结果补齐。

| 参数 | 默认 | 适用范围 |
|---|---|---|
| `--sizes` | 65536、4194304、16777216 | 每个输入的 FP32 元素数。64 的倍数，最高 2²⁶ |
| `--blocks` | 1、一半、全部可用 AIV | 不超过可用数和元素数除以 64 |
| `--slots` | 1、2 | 1 至 16 组独立地址，组数整除每批启动次数 |
| `--batches` | 20 | 每点 12 至 256 批 |
| `--repeats` | 32 | 每批 1 至 1024 次启动 |
| `--warmup` | 4 | 每组地址预热 1 至 128 次 |

三个列表参数均以空格分隔。每轮最多 512 个点，单点设备张量分配上限 1 GiB。默认 56 核计划包含 54 个流量点、1 个最小拷贝和 6 个向量点。此时最大单点分配为 512 MiB，另需运行时和主机缓冲空间。可用 `--sizes 4194304 --blocks 56 --slots 1` 在同一环境追加定向复测。

## 测了什么

| 名称 | 计量口径 | 用途 |
|---|---|---|
| copy | 一读一写，每元素 8 B | GM → UB → GM 纯搬运 |
| add | 两读一写，每元素 12 B | 实际计算 x+y，含向量计算与同步 |
| dual_copy | 两读两写，每元素 16 B | 两路交错搬运到不同输出区 |
| copy/64/1/1 | 一核拷贝 64 个 FP32 | 包含调度、建队及传输的最小任务参照 |
| vf_add | 一个 AIV，1 或 8 条独立累加链 | [依赖链与吞吐实验](vf_notes.md)，仅作诊断 |

[主机计时](probe.asc)在同一条流上记录批首和批尾事件，同步后读取 [ACL 事件耗时](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_0090.html)。每次微秒数为批次毫秒数乘 1000 再除以启动次数。初始化、预热、回读和验证在区间外。每批每个输出改写并检查一个位置，结束后逐元素核对所有有效输出。批内下发不及时也会计入区间，小任务可能受主机下发和频率影响。

单组地址反复使用记作 warm，轮换多组地址记作 rotating。两者描述访问方式，不能证明 L2 驻留或冷启动。有效带宽按逻辑读写字节计算，换算为十进制 GB/s。若需验证实际主存流量，单独用 msOpProf 查看 Memory 和 L2Cache，禁止合并不同采集口径的耗时。

VF 在 2048、8192、32768 轮处采样。若工具可用，采集器会从当前构建提取设备代码并检查 VLOOP 内是否有 1 和 8 条使用不同目标寄存器的 FP32 累加指令。无法识别时返回 CHECK_ASSEMBLY，仍保留搬运结果。两端计时区间重叠时返回 UNRESOLVED。若中间点偏离端点连线超过总耗时差的 10%，或中位数不递增，返回 NONLINEAR。其余情况用端点斜率估算增量成本。编译器改变循环结构时应人工复核。

## 给评估器绑定参照

```bash
python3 -m ascend950_agent.judge ascend950_agent/runs/case.json --calibration ascend950_agent/runs/a.json --calibration ascend950_agent/runs/b.json --json
```

按[评估器说明](../README.md)先冻结实板用例。参考[连接示例](../examples/transfer_demo.json)的字段结构，用真实的独立被测算子记录替换示例。要求 `mode=SIMD`、`layout=ND`、`dtype=fp32`、`contiguous=true`、`scope=acl_event_batch`。形状如 `2048x2048`，所有输入输出须同形。设备、SKU、可用 AIV、频率策略、blocks、slots、repeats、缓存协议、读写数量及元素数要与采集一致。自动绑定不插值，不把已有手工参照与自动参照混用。

同一组标定须有相同的硬件、采样协议、源文件摘要及二进制摘要。按测量点复核，每个点至少两轮，禁止重复计入同一轮。单轮中位数区间宽度除以中位数超过 5% 记作 NOISY。跨轮最大中位数除以最小中位数再减 1 超过 5% 记作 DRIFT。两项均通过才记作 OK。这些是经验筛选条件，单轮区间的统计解释仍依赖样本独立性。

采用各轮中位数的中位数作为参照，用所有轮次的区间外缘覆盖不确定性。参照区间与目标计时区间相交时，保留 OVERLAP。即使通过，输出也只是 reference。判断物理极限还需不可省略的工作量、同边界物理吞吐上界和独立复核。
