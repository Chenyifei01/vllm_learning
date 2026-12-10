# TileLang-DS 算子开发培训：调优手段与实测

> 培训日期：2026-12-16　材料整理：2026-12-09
>
> 范围：只选 **TileLang** 项目里的代码与数据，不包含 AscendC 算子项目。
> 代码来源：`/home/y00936642/ops-tilelang`（DS 算子库）、`/home/y00936642/tilelang`（框架与 Ascend 样例）、
> `/home/y00936642/vllm_learning/sinh算子精度实战`（SIMD/SIMT/流水受控实验）。
> 实测环境：Ascend 950DT，CANN 9.3.0，torch_npu 2.10.0，单卡共享设备。

## 1. 这份材料回答什么

同一个算子，从"能跑"到"接近带宽上限"，通常只差四类动作：

| 主线 | 一句话 | 本材料的主案例 |
|---|---|---|
| **减少冗余计算** | 不算无用结果，不算能复用/能推算的结果 | embedding_grad_reduce 计数 pass、SwiGLU 专家游标、cross_entropy 选路 |
| **减少冗余搬运** | 只搬必需字节，中间结果留在片上 | embedding_lookup 命中/未命中分流、单次命中行直写、融合量化 |
| **SIMD/SIMT 混合** | 稠密规整用 SIMD，稀疏/尾块/散射用 SIMT | prompt_logprobs、cache_kernel、rope、sinh |
| **加深流水** | 用多版本 UB 让 MTE2/VECTOR/MTE3 重叠 | sinh 多缓冲、persistent、rope/quant 的 stage 配置 |
| **算法侧** | 换算法/换复杂度，而不是抠常数 | FlashAttention online softmax、FlashMLA 稀疏 top-k、FWHT |

外加两类"放大器"：**persistent + 固定核数**、**按形状选 tile/算法**；
以及一条底线：**先量屋顶，再谈优化**。

如果听众问"为什么不用 AscendC / Triton"，直接翻到 [06 章](06_why_tilelang.md)：
同一个 Add 的三种写法、代码量/控制力/硬件覆盖对比，以及 DeepSeek MLA 的证据。

> 交付约束提醒：本材料推荐的融合与流水模式都以"单 kernel 内完成"为目标
> （或最多 2 个 kernel）；cross-entropy 的多轮 reduce 只作为"按形状选路"
> 的参考，不要照搬多 kernel 编排。详见 01 章 §4.4。

## 2. 章节目录

| 文件 | 内容 | 建议时长 |
|---|---|---|
| [01_redundant_compute_and_movement.md](01_redundant_compute_and_movement.md) | 减少冗余计算与搬运：4 个正例、2 个反例、流量模型 | 35 min |
| [02_simd_simt.md](02_simd_simt.md) | SIMD/SIMT 模型、纯 SIMD vs 纯 SIMT 实测、3 种混合模式 | 30 min |
| [03_pipeline.md](03_pipeline.md) | 多缓冲/persistent/手动流水、UB 预算、stage 扫描实测 | 30 min |
| [04_other_levers_and_methodology.md](04_other_levers_and_methodology.md) | tile/核数/选路/编译器提示和测量方法论 | 20 min |
| [06_why_tilelang.md](06_why_tilelang.md) | 同一个 Add 的 AscendC/Triton/TileLang 三语言对比，为什么 DeepSeek 选 TileLang | 20 min |
| [07_algorithmic_optimizations.md](07_algorithmic_optimizations.md) | 算法侧：FlashAttention online softmax、FlashMLA 稀疏 top-k、FWHT、online LSE | 30 min |
| [05_appendix.md](05_appendix.md) | 代码索引、原始数据来源、复现命令 | 查阅 |

全程约 3 小时；如果只讲 60 分钟，建议保留 01 的两个 embedding 案例 + 02 的 prompt_logprobs 对比 + 03 的 sinh 流水表 + 06 的三语言对比；算法侧可只讲 07 的 FlashAttention 或 FlashMLA 一个案例。

配套文件：

- [`assets/`](assets/README.md)：关键代码副本 + 原始 msprof 采集
  （`trace.json` / `visualize_data.bin`，用 MindStudio 打开后截图）；
- [`tools/`](tools/README.md)：今日复测脚本（SIMD/SIMT 对照、stage 扫描、
  prompt_logprobs 混合 A/B）；
- [`logs/today_simd_simt.log`](logs/today_simd_simt.log)、
  [`logs/today_pipeline_sweep.log`](logs/today_pipeline_sweep.log)：今日原始输出，
  和正文表格一一对应。

## 3. 一页纸结论（先看这 11 条）

1. **先算账再改代码**：把"逻辑字节数"和"实际搬运字节数"分清楚。embedding_grad_reduce 的未命中行清零占总写流量的大头，优化它就比优化归约本身更值钱（1625.5 → 1383.3 µs，−15%）。
2. **单次命中的行不要绕 fp32 累加器**：bf16/fp16 → fp32 → bf16/fp16 是恒等映射。去掉这趟绕行，全表 1183.5 → 993.7 µs（−16%），VEC 占用 53.9% → 14.1%。
3. **死代码就是性能**：计数 pass 只需要行号，不需要 token 列表。`count_only=True` 跳过整段 SIMD scatter，同场 A/B −4.70%，输出逐位不变。
4. **融合的价值按字节算，不按 kernel 个数算**：SwiGLU 与 per-token 量化融合，H=7168、32768 token、bf16 中间态时，每次调用少搬约 **0.94 GB**（理论上）。
5. **只清零该清零的行**：未命中行才需要显式写 0；命中行的第一次写已经初始化。全表零写 3.7 GB → 2.88 GB。
6. **SIMD 与 SIMT 都在 vector pipe 上，但效率不同**：sinh 同一切分下 SIMD 7.558 µs vs SIMT 10.153 µs；今天复测 vecadd SIMD 5290 µs vs SIMT 6579 µs（+19.6%），FP8 量化 SIMD 155.19 µs vs SIMT 201.28 µs（+22.9%）。
7. **混合编程的典型分工**：SIMD 扫稠密主体（64/128 lane），SIMT 处理尾块、逐行 gather/scatter、短行输出。prompt_logprobs 的"SIMD 扫 topk 主体 + SIMT 补尾部并取 logprob"就是模板；PR #99 实测 4096×4096 从 51.9 → 29.4 µs（−43%），其中 index-first 让 MTE2 流量减半。同一 kernel 只把串行尾/gather 换成 `T.SimtVF`：4096×1024 17.57 → 8.01 µs（2.19×），4096×4096 35.35 → 24.58 µs（1.44×，复测 1.33×）。如果强制纯 SIMD（整行 `logprobs` 读入 UB + mask select），4096×4096 是 75.55 vs 23.88 µs（纯 SIMD 慢 3.16×）。
8. **多缓冲是流水里最稳的收益**：sinh 三组单变量对照都是 −21%~−28%；但更深的 stage 不一定更好——embedding_grad_reduce 的"两拍读前瞻"实测反而慢 4.97%。
9. **固定核数要建在多缓冲之上**：sinh 1024² 上单开 persistent 无收益，64×256 小 tile 单缓冲还慢 8%；4096² 下与多缓冲组合才有 46.001 vs 48.349 µs（−5%）的净收益。
10. **测量本身就是调优的一部分**：同一份 sinh 代码上午 7.558 µs、中午 6.040 µs（差 20%）。只在同一采集窗口内做 A/B，msprof 的 CSV 与 trace 要对账，否则会得出错误结论。
11. **算法侧省的是数量级，tile/流水省的是常数**：FlashAttention 把 attention 矩阵的 HBM 流量从 O(N²) 降到 O(N)；FlashMLA 只读 top-k（prefill 640/4096 ≈ 6.4×）；FWHT 把 O(D²) 降到 O(D log D)（D=128 约 36.6× 更少 FLOPs）。有 baseline 才谈加速比，没有就谈复杂度和实测吞吐。

### 3.1 效果速查表

| 手段 | 案例 | 同场 A/B | 收益 | 章节 |
|---|---|---|---:|---|
| 多缓冲 | sinh 1024² | 6.040 → 4.754 µs | −21% | 03 |
| 多缓冲（三组对照） | sinh 1024² | 6.541→4.772 / 6.579→4.711 µs | −27% / −28% | 03 |
| persistent + 多缓冲 | sinh 4096² | 56.595 → 46.001 µs | −19% | 03 |
| stage 1→2 | vecadd 4096 tile | 8276.81 → 5697.52 µs | −31% | 03 |
| stage 2→3 | vecadd 4096 tile | 5697.52 → 5122.20 µs | −10% | 03 |
| stage 3→4 | vecadd 4096 tile | 5122.20 → 5380.16 µs | **+5%** | 03 |
| 纯 SIMD vs 纯 SIMT | sinh 1024² | 10.153 → 7.558 µs | 1.34× | 02 |
| SIMD vs SIMT | vecadd 2^30 | 6578.80 → 5290.38 µs | +19.6% | 02 |
| SIMD vs SIMT | FP8 量化 8192² | 201.28 → 155.19 µs | +22.9% | 02 |
| SIMD+SIMT 混合（index-first + SimtVF 尾/gather） | prompt_logprobs 4096×4096 | 51.9 → 29.4 µs | **−43%** | 02 |
| 混合 vs SIMD+串行标量 | prompt_logprobs 4096×1024 | 17.57 → 8.01 µs | **2.19×** | 02 |
| 混合 vs SIMD+串行标量 | prompt_logprobs 4096×4096 | 35.35 → 24.58 µs | **1.44×**（复测 1.33×） | 02 |
| 纯 SIMD（整行读+mask） vs 混合 | prompt_logprobs 4096×4096 | 75.55 → 23.88 µs | **3.16×** | 02 |
| 单次命中行直写 | embedding_grad_reduce 全表 | 1183.5 → 993.7 µs | −16% | 01 |
| 只清零未命中行 | embedding_grad_reduce 全表 | 1625.5 → 1383.3 µs | −15% | 01 |
| 计数 pass 跳过 token scatter | embedding_grad_reduce 全表 | 997.76 → 950.91 µs | −4.70% | 01 |
| 未命中行 SIMD 清零 | embedding_lookup all-miss | 1.87 → 0.17 µs | 约 11× | 01 |
| 12 行 tile | embedding_lookup | 29.4 → 29.0 µs | −1.4% | 01 |
| 两拍读前瞻（反例） | embedding_grad_reduce | 基线 → 更慢 | **+4.97%** | 01/03 |

> vecadd 是严格的单变量对照；FP8 样例的 SIMT/SIMD 两条路径各自选择了不同
> tile 组织，属于"两条完整实现路径"的对比，不是严格单变量。详见 02 章。

## 4. 数据口径

材料里混有三类数据，引用时必须带上下文，**不要跨会话直接算百分比**：

| 标签 | 来源 | 口径 |
|---|---|---|
| `sinh-*` | `sinh算子精度实战/`，2026-12-08 | Ascend 950DT，1650 MHz，msprof `Task Duration`，同窗口受控 A/B；原始 CSV/trace 在 `perf_data/` 与 `msprof_*/` |
| `ops-*` | `ops-tilelang` 的 commit message 与 `docs/`，2026-11-18 ~ 11-23 | Ascend 950DT，`do_bench(backend='msprof')`，多数为同场 A/B；具体版本见各章脚注 |
| `today-*` | 2026-12-09 本机复测 | Ascend 950DT 共享单卡，tilelang `0.1.16+git37d66396`，msprof 后端；vecadd/流水扫描 `warmup=30, repeat=10`，FP8 样例 `warmup=30, repeat=50`；只作趋势对比 |
| `pr-99` | `lwwangcgz/TileKernels-Nightly` PR #99 | Ascend 950DT；before/after benchmark 表；`Ratio` 列按 PR 原表保留；132 项测试通过（含 120 泛化用例） |

`today-*` 复测需要绕过本机不支持的 `aclrtDeviceL2CacheFlush`（错误码 207000）：

```python
import tilelang.profiler.bench as bench_mod
import tilelang.profiler.msprof as msprof_mod
import tilelang.profiler.torch_bench as torch_bench_mod
for mod in (bench_mod, msprof_mod, torch_bench_mod):
    mod._flush_cache = lambda cache: None
```

这是该设备的历史口径（`ops-tilelang` 的 embedding_grad_reduce benchmark 文档也记录了同样的处理），不是通用做法。

## 5. 代码来源与版本

| 仓 | 用途 | 关键提交/文件 |
|---|---|---|
| `ops-tilelang` | DS 算子库（本材料主案例） | `443d22e`（embedding_grad_reduce 性能版）、`5141e54`/`9d7f793`（embedding_lookup）、`3d6fa83`（当前 HEAD） |
| `tilelang` | 框架、Ascend 示例、Ascend 编程技能 | `examples/ascend/example_vecadd.py`、`example_per_token_cast_to_fp8.py`、`.agents/skills/tilelang-ascend/`、`docs/programming_guides/software_pipeline.md` |
| `vllm_learning/sinh算子精度实战` | SIMD/SIMT、多缓冲、persistent 受控实验 | `sinh_simd.py`、`sinh_simt.py`、`sinh_simd_pipelined.py`、`sinh_simd_persistent.py`、`Sinh算子实验文档.md` |
| `TileKernels-Nightly` PR #99 | prompt_logprobs 的 SIMD+SIMT 混合优化实测 | <https://github.com/lwwangcgz/TileKernels-Nightly/pull/99> |

> `embedding_grad_reduce` 的最终代码不在 `ops-tilelang` 当前 HEAD（该算子已从 master 移除），
> 本材料引用的是性能收尾提交 `443d22e` 的快照；所有代码摘录都标注了该提交。

## 6. 建议讲法

1. 先用第 3 节的一页纸结论"立靶"，让学员知道每个手段的量级。
2. 01 章每个案例按"瓶颈在哪 → 改了什么 → 同场 A/B 多少 → 什么时候不适用"四段讲。
3. 02 章先讲硬件模型，再放 sinh/vecadd/FP8 三组对照，最后讲混合编程的三种分工。
4. 03 章先讲 `T.Pipelined + annotate_buffer_versions` 的最小闭包，再讲 sinh 的受控表，最后用反例收尾。
5. 04 章当作"工具箱 + 避坑指南"，不展开全部代码。
6. 06 章用同一个 Add 的三语言对比回答"为什么不是 AscendC/Triton"，控制力/生产力/硬件覆盖三张表讲清楚。
7. 07 章按"复杂度 → 代码 → 实测/削减因子"讲；时间不够就只讲 FlashAttention 或 FlashMLA 一个案例，并强调"有 baseline 才谈加速比"。
8. 每章末尾的"检查清单"可以直接当课后练习。
