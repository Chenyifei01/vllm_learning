# 代码副本索引

本目录是培训材料用到的关键代码副本，**原始路径**和所属章节见下表。
代码版权/许可证以原文件头为准；这里只做教学归档。

| 文件 | 章节 | 原始路径 | 说明 |
|---|---|---|---|
| `sinh_simd.py` | 02/03 | `vllm_learning/sinh算子精度实战/sinh_simd.py` | 纯 SIMD，单缓冲；默认 4096² |
| `sinh_simd_pipelined.py` | 02/03 | `vllm_learning/sinh算子精度实战/sinh_simd_pipelined.py` | SIMD + `T.Pipelined` 多缓冲；`--print-ub` 调试开关 |
| `prompt_logprobs_kernel.py` | 02 | `ops-tilelang/src/cann_ops_tilelang/sampling/prompt_logprobs_kernel.py` | 单 kernel、index-first、SIMD 主体 + SIMT 尾/gather |
| `prompt_hybrid_bench.py` | 02 §2.2 | `1216didi_tilelang_training/tools/prompt_hybrid_bench.py` | 混合 vs 串行标量 A/B 复现脚本 |
| `prompt_logprobs_trace.py` | 02/素材 | `1216didi_tilelang_training/assets/code/prompt_logprobs_trace.py` | 生成 pure_simd/hybrid/serial 的 msprof trace，供 MindStudio 打开 |
| `device_assert_demo.py` | 调试 | `1216didi_tilelang_training/assets/code/device_assert_demo.py` | `T.device_assert` pass/fail 演示；输出在 `assets/logs/` |
| `example_vecadd.py` | 02 | `tilelang/examples/ascend/example_vecadd.py` | SIMD/SIMT + 多缓冲 vector add |
| `example_per_token_cast_to_fp8.py` | 02 | `tilelang/examples/ascend/example_per_token_cast_to_fp8.py` | SIMD/SIMT FP8 per-token 量化 |
| `flash_attention_core.py` | 07 | `tilelang/examples/ascend/flash_attention/core.py` | FlashAttention online softmax（Ascend 950） |
| `flashmla_kernel.py` | 07 | `tilelang/examples/ascend/flashmla/kernel.py` | FlashMLA 稀疏 top-k（Ascend 950） |
| `hadamard_transform_kernel.py` | 07 | `ops-tilelang/src/cann_ops_tilelang/tensor/hadamard_transform_kernel.py` | Fast Walsh-Hadamard 蝶形 |
| `cross_entropy_counted.py` | 07 | `ops-tilelang/src/cann_ops_tilelang/loss/impl/cross_entropy_counted.py` | online LSE（一遍 max/sum） |
| `add/ascendc/add_example.h` | 06 | `cann/ops-math/examples/add_example/op_kernel/add_example.h` | AscendC Add device class（约 125 行） |
| `add/ascendc/add_example.cpp` | 06 | 同上 `op_kernel/add_example.cpp` | kernel 入口（38 行） |
| `add/ascendc/add_example_tiling.cpp` | 06 | 同上 `op_host/add_example_tiling.cpp` | host tiling（158 行） |
| `add/ascendc/add_example_def.cpp` | 06 | 同上 `op_host/add_example_def.cpp` | op 定义（54 行） |
| `add/ascendc/add_example_infershape.cpp` | 06 | 同上 `op_host/add_example_infershape.cpp` | infershape（47 行） |
| `add/triton/add.py` | 06 | 按 Triton 官方 vector-add 教程整理 | 约 20 行 GPU Add |
| `add/tilelang/add.py` | 06 | 按 `example_vecadd.py` 精简 | 约 30 行 Ascend 950 Add |

> `sinh_simd.py` / `sinh_simd_pipelined.py` 的 4096 默认值、`--m/--n` 和
> `--print-ub` 改动见 2026-12-10 的 `feat(sinh)` 提交；本目录副本与仓库
> 当前版本一致。
