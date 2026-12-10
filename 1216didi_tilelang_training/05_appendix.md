# 05 附录：代码索引、数据来源与复现

## A. 代码索引

### A.1 减少冗余计算/搬运（第 01 章）

| 内容 | 路径 | 行/提交 |
|---|---|---|
| embedding_lookup 行填充：命中 copy / 未命中 SIMD 清零 | `ops-tilelang/src/cann_ops_tilelang/tensor/embedding_lookup_kernel.py` | 145–176 |
| embedding_lookup tile/版本启发式 | 同上 | 44–60 |
| embedding_lookup 主循环（Persistent + 行流水 + block/tail 路径） | 同上 | 251–297 |
| embedding_grad_reduce 计数 pass 跳过 token scatter | `ops-tilelang@443d22e src/cann_ops_tilelang/tensor/embedding_grad_reduce_kernel.py` | 284–327 |
| embedding_grad_reduce 单次命中行直写 + assume 提示 | 同上 | 386–455 |
| embedding_grad_reduce 只清零未命中行 | 同上 | 457–480 |
| embedding_grad_reduce 重复行收尾 cast | 同上 | 476–490 |
| SwiGLU 单调专家游标 | `ops-tilelang/src/cann_ops_tilelang/quant/swiglu_forward_kernel.py` | 73–79 |
| SwiGLU clamp 计数（MODE_MERGING + 一次 vcadd） | 同上 | 113–145 |
| SwiGLU + per-token 量化融合 | 同上 | 193–421 |
| 短 SF 行用 SIMT 标量写 | 同上 | 397–403 |
| per-token cast-and-cast-back 融合 | `ops-tilelang/src/cann_ops_tilelang/quant/per_token_cast_and_cast_back_kernel.py` | 582–619 |
| per-token tile 搜索 / 并行度 cap | 同上 | 17–113 |
| Muon 单 kernel、迭代常驻 L1 | `ops-tilelang/src/cann_ops_tilelang/optim/muon_update_kernel.py` | 1–31（docstring） |
| RoPE cos/sin 复用 + head 展开 | `ops-tilelang/src/cann_ops_tilelang/attention/rope_kernel.py` | 56–77 |
| Cross-entropy 按形状选路 | `ops-tilelang/src/cann_ops_tilelang/loss/cross_entropy.py` | 73–107 |
| 故意重复小表以避免跨核栅栏 | `ops-tilelang/src/cann_ops_tilelang/sampling/schedule_mtp_varlen_kernel.py` | 140–162 |
| KV cache 量化+散射融合 | `ops-tilelang/src/cann_ops_tilelang/attention/cache_kernel.py` | 153–180 |

### A.2 SIMD/SIMT（第 02 章）

| 内容 | 路径 | 行 |
|---|---|---|
| sinh 纯 SIMD | `vllm_learning/sinh算子精度实战/sinh_simd.py` | 48–59 |
| sinh 纯 SIMT | `sinh_simt.py` | 38–44 |
| prompt_logprobs：行数分档 / UB 32 B 对齐（PR #99） | `ops-tilelang/src/cann_ops_tilelang/sampling/prompt_logprobs_kernel.py` | 15–22, 42–44 |
| prompt_logprobs：单 kernel grid + SIMD 主体 + SIMT 尾/gather（PR #99） | 同上 | 53–112 |
| prompt_logprobs 混合 vs 串行标量复现脚本 | `1216didi_tilelang_training/tools/prompt_hybrid_bench.py` | 全文 |
| prompt_logprobs pure_simd/hybrid/serial trace 采集 | `1216didi_tilelang_training/assets/code/prompt_logprobs_trace.py` | 全文 |
| cache：SIMD 量化/打包 + SIMT 散射 | `ops-tilelang/src/cann_ops_tilelang/attention/cache_kernel.py` | 153–180 |
| RoPE 快路径谓词与 stage 选择 | `ops-tilelang/src/cann_ops_tilelang/attention/rope_kernel.py` | 37–53 |
| vecadd SIMD/SIMT 对照样例 | `tilelang/examples/ascend/example_vecadd.py` | 11–44 |
| FP8 量化 SIMD/SIMT 对照样例 | `tilelang/examples/ascend/example_per_token_cast_to_fp8.py` | 17–170 |
| FP8 样例的 fragment layout 与 latency 注解 | 同上 | 60–70, 132 |

### A.3 选型对比（第 06 章）

| 内容 | 路径 | 说明 |
|---|---|---|
| AscendC Add 样例 | `cann/ops-math/examples/add_example/` | device kernel `op_kernel/add_example.h`（125 行）、入口 38 行、host tiling 158 行、op def 54 行、infershape 47 行 |
| Triton Add | Triton 官方 vector-add 教程 | 约 20 行（kernel + launcher） |
| TileLang Ascend Add | `tilelang/examples/ascend/example_vecadd.py` | 完整可跑版；核心 kernel 约 25 行 |
| TileLang CUDA Add | `tilelang/examples/elementwise/example_elementwise_add.py` | CUDA backends 的同类写法 |
| DeepSeek MLA 性能说明 | `tilelang/examples/deepseek_mla/README.md` | ~80 行 Python，性能对齐 FlashMLA，超过 FlashInfer/Triton |
| DeepSeek V3.2 稀疏 MLA | `tilelang/examples/deepseek_v32/README.md` | pipelined 版本接近 600 TFLOPs（H800） |
| A2/A3 DeepSeek V4 | `tilelang-ascend/examples/deepseek_v4/` | A2/A3 生态仓里的 DS 算子示例 |

### A.4 流水（第 03 章）

| 内容 | 路径 | 行 |
|---|---|---|
| sinh 只做多缓冲 | `sinh算子精度实战/sinh_simd_pipelined.py` | 49–82 |
| sinh 固定核数 + 多缓冲 | `sinh_simd_persistent.py` | 38–80 |
| RoPE 4 级流水 + 多版本 | `ops-tilelang/src/cann_ops_tilelang/attention/rope_kernel.py` | 88–132 |
| per-token cast stage/tile 预算 | `ops-tilelang/src/cann_ops_tilelang/quant/per_token_cast_and_cast_back_kernel.py` | 42–123 |
| SwiGLU 3 级 / 融合量化 2 级 | `ops-tilelang/src/cann_ops_tilelang/quant/swiglu_forward_kernel.py` | 27, 183–225 |
| embedding_lookup 行流水 | `ops-tilelang/src/cann_ops_tilelang/tensor/embedding_lookup_kernel.py` | 178–215, 251–297 |
| embedding_grad_reduce 行版本预算 | `vllm_learning/embedding_grad_reduce/embedding_grad_reduce简述及算子分析.md` | §7 |
| 手动双缓冲（flag + slot） | `ops-tilelang/src/cann_ops_tilelang/attention/kv_index_cat_kernel.py` | 44–100 |
| 框架流水注解指南 | `tilelang/docs/programming_guides/software_pipeline.md` | 全文 |
| Ascend 调度/版本/同步参考 | `tilelang/.agents/skills/tilelang-ascend/references/synchronization.md` | 全文 |
| Ascend 性能测量指南 | `tilelang/.agents/skills/tilelang-ascend/SKILL.md` | §12 |

---

### A.5 算法侧（第 07 章）

| 内容 | 路径 | 说明 |
|---|---|---|
| FlashAttention online softmax | `tilelang/examples/ascend/flash_attention/core.py` | 主循环 397；`softmax` 102/178；`accumulate_output` 197 |
| FlashMLA 稀疏 top-k | `tilelang/examples/ascend/flashmla/kernel.py` | `softmax_vf` 78；`load_metadata` 192；`gather_kv` 231；主循环 455 |
| Sparse MLA（ops） | `ops-tilelang/src/cann_ops_tilelang/attention/sparse_mla_fwd_kernel.py` | NPU 稀疏 MLA；文档 `docs/sparse_mla_fwd/README.md` |
| Fast Walsh-Hadamard | `ops-tilelang/src/cann_ops_tilelang/tensor/hadamard_transform_kernel.py` | paired 44；shuffle 70 |
| online LSE | `ops-tilelang/src/cann_ops_tilelang/loss/impl/cross_entropy_counted.py` | `update_row_statistics` 19 |
| online 统计（row） | `ops-tilelang/src/cann_ops_tilelang/loss/impl/cross_entropy_row.py` | `compute_online_statistics` 245 |

## B. 数据来源

### B.1 sinh 受控实验（`sinh-*`）

- 主文档：`vllm_learning/sinh算子精度实战/Sinh算子实验文档.md` §7.4 / §7.5；
- 摘要：`sinh算子精度实战/README.md`；
- 原始采集：`sinh算子精度实战/perf_data/`、`msprof_*/OPPROF_*/`；
- 环境：Ascend 950DT，CANN 9.3.0，1650 MHz，1024×1024 fp32（4096² 另测）。
- 2026-12-10 另采 4096² 的 SIMD / SIMD 多缓冲流水两份：54.936 / 47.192 µs，
  512 个 block，见 `perf_data/simd_4096/` 与 `perf_data/simd_pipelined_4096/`；
  与 1024 表不是同一窗口。

关键表：

| 配置 | 1024² Task Duration | 4096² Task Duration |
|---|---:|---:|
| 128×256 单缓冲（E0） | 6.040 µs | 56.595 µs |
| 64×256 × 2 多缓冲（E1） | 4.754 µs | 48.349 µs |
| 56 核 persistent + 多缓冲（E3） | 4.711 µs | 46.001 µs |
| 56 核 persistent 单缓冲 | 6.579 µs | 59.470 µs |
| SIMD vs SIMT（单缓冲） | 7.558 vs 10.153 µs | — |

### B.2 ops-tilelang 性能提交（`ops-*`）

| 提交 | 内容 | 关键数字 |
|---|---|---|
| `2fa8398` | 去掉单次命中行的 fp32 绕行 + 结构整理 | 1183.5 → 993.7 µs（−16%）；VEC 53.9% → 14.1% |
| `03eb9e1` | 只清零未命中行 | 1625.5 → 1383.3 µs（−15%）；零写 3.7 → 2.88 GB |
| `443d22e` | 计数 pass 跳过 token scatter | 997.76 → 950.91 µs（−4.70%） |
| `80bd384` | 复用 fp32 输出作 workspace | 峰值内存 7.8 → 4.3 GB |
| `1f79f10` | P1/P2/P3 总结（P3 回退） | P3 慢 4.97% |
| `5141e54` | embedding_lookup 未命中行 SIMD 清零 | all-miss 1.87 → 0.17 µs；hit 30.23 → 29.09 µs |
| `9d7f793` | embedding_lookup 12 行 tile | 29.4 → 29.0 µs |
| `5aa4341` | 框架 `ac88f5bc` 回归 | 分片 149.8 → 131 µs；H=4096 54.4 → 51 µs |
| `1f79f10` / `443d22e` | 最终回归（P2 采纳后） | 950.91 µs / 2.68 TB/s；零写 584.8 µs = 3.17 TB/s |

> 这些数字来自不同轮次，每行都是独立的同场 A/B；不要跨行相乘。
> 详细上下文见 `ops-tilelang` 各 commit message 和 `docs/tensor/embedding_grad_reduce.md`。

### B.3 今日复测（`today-*`，2026-12-09）

日志：

- `logs/today_simd_simt.log`；
- `logs/today_pipeline_sweep.log`。

环境：Ascend 950DT 共享单卡，tilelang `0.1.16+git37d66396`，
torch_npu 2.10.0，CANN 9.3.0；msprof 后端；vecadd 与流水扫描用
`warmup=30, repeat=10`，FP8 样例用 `warmup=30, repeat=50`；
`aclrtDeviceL2CacheFlush` 按本机历史口径 patch 为 no-op。

**SIMD vs SIMT**：

| 样例 | 规模 | SIMT | SIMD |
|---|---|---:|---:|
| vecadd | N = 2^30 fp32 | 6578.80 µs / 1958.55 GB/s | 5290.38 µs / 2435.53 GB/s |
| FP8 per-token 量化 | 8192 × 8192 fp32 | 201.28 µs / 1677.43 GB/s | 155.19 µs / 2175.62 GB/s |

**流水 stage/tile 扫描**（vecadd，N = 2^30，64 block）：

| tile | stages | UB 计划 | Task Duration | 带宽 |
|---:|---:|---:|---:|---:|
| 4096 | 1 | 48 KiB | 8276.81 µs | 1556.75 GB/s |
| 4096 | 2 | 96 KiB | 5697.52 µs | 2261.49 GB/s |
| 4096 | 3 | 144 KiB | 5122.20 µs | 2515.50 GB/s |
| 4096 | 4 | 192 KiB | 5380.16 µs | 2394.89 GB/s |
| 8192 | 1 | 96 KiB | 6803.48 µs | 1893.87 GB/s |
| 8192 | 2 | 192 KiB | 5285.46 / 5326.31 µs | 2437.80 / 2419.10 GB/s |
| 2048 | 2 | 48 KiB | 7244.75 µs | 1778.52 GB/s |

### B.4 prompt_logprobs PR #99（`pr-99`）

来源：<https://github.com/lwwangcgz/TileKernels-Nightly/pull/99>，Ascend 950DT。
当前 `ops-tilelang` 的 `prompt_logprobs_kernel.py` 与该优化后的实现对应。

| Shape（N × K） | 优化前 | 优化后 | 提升 | PR 原表 Ratio |
|---|---:|---:|---:|---:|
| 256 × 1024 | 4.2 µs | 3.7 µs | −12% | 1.06× |
| 4096 × 1024 | 17.9 µs | 11.0 µs | −39% | 1.03× |
| 256 × 4096 | 6.4 µs | 5.5 µs | −14% | 1.08× |
| 4096 × 4096 | 51.9 µs | 29.4 µs | −43% | 1.04× |

优化点：index-first（只搬 4 B/元素的 token_index，MTE2 减半）、单 kernel
SIMT 风格 grid（单波一核一块 / 多波连续块区间）、标量尾与 gather 的
`T.SimtVF` 化、批量 prompt 拷贝 + 行数按 K 分档 + UB 32 B 对齐。
四项 benchmark 全部在阈值内（≤15%）、无回退；132 项测试通过（含 120 项
泛化用例：奇数 K、stride、missing/partial、尾块）。

> `Ratio` 列按 PR 原表保留，口径以 PR 为准；它不是 before/after 的加速比
> （加速比看"提升"列，例如 4096×4096 为 51.9/29.4≈1.77×）。

**2026-12-10 同窗口 A/B（只改尾/gather 的执行方式）**：

| N | K | SIMD+串行标量 | SIMD+SimtVF | 时间降幅 | 加速比 |
|---:|---:|---:|---:|---:|---:|
| 4096 | 1024 | 17.57 µs | **8.01 µs** | −54.4% | **2.19×** |
| 4096 | 4096 | 35.35 µs | **24.58 µs** | −30.5% | **1.44×** |
| 4096 | 4096（真纯 SIMD，整行读+mask） | 75.55 µs | **23.88 µs** | −68.4% | **3.16×** |

条件：Ascend 950DT，56 AIV，msprof，`warmup=10, repeat=20`，两变体交替
3 轮取中位数；输出逐位相等。K=4096 第二次复测 34.73 → 26.06 µs（1.33×），
区间 1.33–1.44×。真纯 SIMD 的 trace 在
`assets/data/prompt_logprobs_pure_simd_trace/`，混合 trace 在
`assets/data/prompt_logprobs_hybrid_trace/`。复现：
`tools/prompt_hybrid_bench.py --n 4096 --k 1024,4096`；
trace：`assets/code/prompt_logprobs_trace.py --mode pure_simd|hybrid`。

### B.5 屋顶参考（`roof-*`）

| 来源 | 数据 |
|---|---|
| `ops-tilelang/docs/hadamard_transform/README.md` | 同卡饱和带宽 3043.69 GB/s；最大档 2528.88 GB/s（83.09%） |
| `ops-tilelang/docs/adamw_update/README.md` | 大 shape 相对 CANN `ApplyAdamWV2` 3.35× |
| `ops-tilelang` embedding_lookup commit `5141e54` | 同形 D2D copy 3002 GB/s；kernel 3051 GB/s |
| `ops-tilelang` embedding_grad_reduce doc | 纯写微基准 3.41 TB/s；清零 3.17 TB/s（93%）；全表 2.68 TB/s |
| `ops-tilelang` embedding_grad_reduce doc | CANN `EmbeddingDenseGradV2` 2208 µs（同 shape） |

---

### B.6 选型证据（第 06 章）

| 结论 | 来源 |
|---|---|
| TileLang MLA 约 80 行 Python，性能与 FlashMLA 相当，明显超过 FlashInfer/Triton | `tilelang/examples/deepseek_mla/README.md` |
| V3.2 sparse MLA pipelined 版本接近 600 TFLOPs（H800 SXM） | `tilelang/examples/deepseek_v32/README.md` |
| V3.2 backward / top-k / V4 operators 等在 TileLang release notes 中 | `tilelang/README.md`（Latest News） |
| AscendC Add 样例核心文件约 420 行（device kernel 约 125 行） | `cann/ops-math/examples/add_example/` 行数统计 |
| A2/A3 有 DeepSeek V4 示例 | `tilelang-ascend/examples/deepseek_v4/` |
| TileLang 多后端：CUDA/HIP/Ascend 950；A2/A3 走生态仓 | `tilelang/README.md` 支持表 |

> 第 06 章的"为什么 DeepSeek 选 TileLang"分成两层：公开事实（上表）和工程推断
> （负载需要显式控制、跨 NVIDIA/Ascend 复用、可改编译器）。讲课时建议明确区分，
> 不要把推断说成 DeepSeek 官方声明。

### B.7 算法侧数据（第 07 章）

| 案例 | 数据 | 来源 | 口径 |
|---|---|---|---|
| FlashAttention MHA | 26.8 us / 320.1 TFLOPS vs Torch SDPA 28.94 us / 296.8 TFLOPS | `examples/ascend/flash_attention/README.md` | Ascend 950，BF16；同一算法实现对比 |
| FlashAttention GQA | 3030 us / 362.8 TFLOPS vs Torch 2864 us / 383.9 TFLOPS | 同上 | Torch 快 1.06×，如实记录 |
| FlashAttention backward | 6.418 ms / 428.3 TFLOPS vs 6.834 ms / 402.19 | 同上 | 实现优化，不是算法变化 |
| FlashMLA prefill/decode | 405 / 362 TFLOPS | `examples/ascend/flashmla/README.md` | Ascend 950DT，CANN 9.3.0；无 dense baseline |
| Sparse MLA（ops） | 121.2 us / 39.6 GB/s；98.2/92.6；129.6/73.9 | `docs/sparse_mla_fwd/README.md` | Ascend950DT；MTE2 98% |
| FWHT | 53.07 us / 2528.88 GB/s / 83.09%；40.61/81.45；28.08/78.52 | `docs/hadamard_transform/README.md` | Ascend 950，BF16；无 dense baseline |
| online LSE | 无对照表 | `tests/loss/test_cross_entropy.py:62` | 只有代码/原理 |

> 第 07 章的原则：有 baseline 才谈加速比；没有 baseline 只谈复杂度削减和
> 实测吞吐，不把算法因子当成实测加速比。

## C. 环境与版本

| 项 | 值 |
|---|---|
| NPU | Ascend 950DT（`torch.npu.get_device_properties(0).vector_core_num` = 56） |
| CANN | 9.3.0（部分 ops 数据来自 `9.3.0~weekly.20261021.01`） |
| torch / torch_npu | 2.10.0 / 2.10.0 |
| tilelang（今日复测） | `0.1.16+git37d66396`，源码树 `/home/y00936642/tilelang` |
| ops-tilelang | 当前 HEAD `3d6fa83`；embedding_grad_reduce 引用快照 `443d22e` |
| 设备共享 | 是；绝对时延存在 10%~20% 漂移，跨会话只作量级参考 |

---

## D. 复现命令

### D.1 今日 SIMD/SIMT 对照

```bash
cd /home/y00936642/tilelang
python -u /home/y00936642/vllm_learning/1216didi_tilelang_training/tools/simd_simt_bench.py
```

### D.2 今日流水扫描

```bash
cd /home/y00936642/tilelang
python -u /home/y00936642/vllm_learning/1216didi_tilelang_training/tools/pipeline_sweep.py
```

### D.3 sinh 实验

```bash
cd /home/y00936642/vllm_learning/sinh算子精度实战
python sinh_simd.py
python sinh_simt.py
python sinh_simd_pipelined.py
python sinh_simd_persistent.py
```

msprof 采集命令见 `sinh算子精度实战/README.md`（`msprof op --output=...
--kernel-name=main_kernel --aic-metrics=Default,PipeTimeline ...`）。

> `sinh_simd_pipelined.py` 的调试打印已改为 `--print-ub` 开关，默认关闭；
> 采性能时不要加该开关（03 章 §1.1 有说明）。

### D.4 ops-tilelang 性能回归

```bash
cd /home/y00936642/ops-tilelang
pytest tests/tensor/test_embedding_lookup.py -m benchmark --run-benchmark
pytest tests/tensor/test_embedding_grad_reduce.py -m benchmark --run-benchmark  # 若分支包含该算子
```

测试参数规模用 `OPS_TILELANG_TEST_LEVEL=0|1|2` 控制；基线刷新用
`--refresh-baseline`。

### D.5 导出 embedding_grad_reduce 快照

该算子不在当前 HEAD，直接按提交导出：

```bash
cd /home/y00936642/ops-tilelang
git show 443d22e:src/cann_ops_tilelang/tensor/embedding_grad_reduce_kernel.py \
  > /tmp/embedding_grad_reduce_kernel.py
git show 443d22e:docs/tensor/embedding_grad_reduce.md \
  > /tmp/embedding_grad_reduce.md
```

---

## E. 已知限制与引用注意

1. **`embedding_grad_reduce` 不在 ops-tilelang 当前 HEAD**：它存在于历史
   提交（如 `443d22e`），本材料引用的是该快照。复现前先确认分支/提交。
2. **跨会话数字不可直接算百分比**：设备状态、共享租户、CANN 版本都会影响；
   所有"改前/改后"必须同窗口重采。
3. **今日复测是共享设备上的单次会话**：绝对值只用于趋势；报告里已注明
   重复测量的漂移（如 8192/stages=2 的 5285.46 vs 5326.31 µs）。
4. **流量模型是理论值**：0.94 GB / 0.47 GB 等按字节数计算，不含对齐、
   填充、实际 DMA 效率；讲课时明确标"理论"。
5. **结构性收益没有实测**：Muon 的"1 kernel / 无 GM 中间矩阵"来自实现
   设计与 docstring，仓内没有独立 A/B；不要把它和 embedding 的实测数字
   混在一张表里比较。
6. **`aclrtDeviceL2CacheFlush` 207000**：本机不支持，`do_bench` 的默认
   flush 会失败；材料中的复测脚本按历史口径 patch 为 no-op。换机器要
   重新确认。

---

## F. 候选技术清单（按培训时长取舍）

如果时间不够讲完所有章节，可以按"效果量级 / 讲解成本"挑：

| 优先级 | 技术点 | 代码/数据 | 效果量级 | 讲解成本 |
|---|---|---|---|---|
| P0 | 多缓冲 + `T.Pipelined` | sinh E0→E1 | −21% | 低 |
| P0 | 单次命中行直写（去掉 fp32 绕行） | embedding_grad_reduce | −16% | 中 |
| P0 | 纯 SIMD vs 纯 SIMT | sinh / vecadd / FP8 | 20%~34% | 低 |
| P0 | 三语言 Add 对比 + 选型 | 第 06 章 | 代码量/控制力/硬件覆盖 | 低 |
| P1 | 只清零未命中行 | embedding_grad_reduce | −15% | 低 |
| P1 | stage 深度扫描（含回退） | 今日 vecadd 扫描 | −31% / +5% | 低 |
| P1 | persistent + 多缓冲 | sinh 4096² | −19% | 中 |
| P1 | SIMD 未命中清零 | embedding_lookup | 11×（all-miss） | 低 |
| P1 | 算法侧：FlashAttention online softmax | 第 07 章 | 320.1 TFLOPS；1.08× vs SDPA | 中 |
| P1 | 算法侧：FlashMLA 稀疏 top-k | 第 07 章 | 405/362 TFLOPS；KV 少 6.4× | 高 |
| P2 | 算法侧：Fast Walsh-Hadamard | 第 07 章 | 83% roof；理论少 36.6× FLOPs | 中 |
| P2 | 算法侧：online LSE | 第 07 章 | 原理/代码，无对照表 | 低 |
| P2 | 计数 pass 瘦身 | embedding_grad_reduce | −4.7% | 中 |
| P2 | 融合 SwiGLU + 量化 | swiglu_forward_kernel | 理论 0.94 GB/次 | 中 |
| P2 | 融合量化 + 反量化 | per_token_cast_and_cast_back | 理论省 1/3 字节 | 中 |
| P1 | 混合编程：SIMD 主体 + SIMT 尾/gather | prompt_logprobs（PR #99） | −39%~−43% | 中 |
| P1 | 同算子纯 SIMD vs 混合 | prompt_logprobs 4096×4096 | 纯 SIMD 慢 3.16× | 中 |
| P2 | 混合编程：SIMD 量化 + SIMT 散射 | cache_kernel | 定性 | 中 |
| P2 | RoPE 快路径选路 | rope_kernel | 定性 | 低 |
| P3 | 手动双缓冲 / flag | kv_index_cat | 定性 | 高 |
| P3 | cross-entropy 按形状选路 | loss/cross_entropy.py | 定性 | 高 |
| P3 | Muon 全片上迭代 | muon_update_kernel | 结构性 | 高 |
| 反例 | P3 两拍前瞻 / 固定核数单开 / stage 4 | 各章 | 回退 5% | 低 |
