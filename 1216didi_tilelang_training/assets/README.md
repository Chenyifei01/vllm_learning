# 素材包：代码 + 原始流水采集

本目录只放**原始素材**：关键代码、msprof 采集（CSV + `trace.json` +
`visualize_data.bin`）、A/B 数据。**不包含自绘流水图**——流水图请用
MindStudio 打开 `data/` 下的 OPPROF 采集后自己截图。

## 目录

```text
assets/
├── code/                       # 各章关键代码（副本，原始路径见 code/README.md）
│   ├── sinh_simd.py
│   ├── sinh_simd_pipelined.py
│   ├── prompt_logprobs_kernel.py
│   ├── prompt_hybrid_bench.py
│   ├── example_vecadd.py
│   ├── example_per_token_cast_to_fp8.py
│   ├── flash_attention_core.py
│   ├── flashmla_kernel.py
│   ├── hadamard_transform_kernel.py
│   ├── cross_entropy_counted.py
│   └── add/
│       ├── ascendc/            # AscendC Add 的 5 个核心文件
│       ├── triton/add.py       # Triton Add
│       └── tilelang/add.py     # TileLang Ascend Add
├── data/
│   ├── sinh_simd_4096/OPPROF_...               # 纯 SIMD，单缓冲 4096²
│   ├── sinh_simd_pipelined_4096/OPPROF_...     # 纯 SIMD，多缓冲 4096²
│   ├── prompt_logprobs_hybrid_trace/OPPROF_... # SIMD+SimtVF 混合（有 Warp 事件）
│   ├── prompt_logprobs_serial_trace/OPPROF_... # 同算子串行基线（无 Warp 事件）
│   └── prompt_hybrid_ab.csv                    # 混合 vs 串行标量 A/B
└── README.md
```

## 你要的两类 trace

| 类型 | 文件 |
|---|---|
| **纯 SIMD** | `data/sinh_simd_4096/OPPROF_20261210065354_SBOORAXDHUPMDJUL/trace.json` |
| **SIMD/SIMT 混合** | `data/prompt_logprobs_hybrid_trace/OPPROF_20261210075640_OKTYIOALNZOBPOHM/trace.json` |
| 同算子串行基线（对照） | `data/prompt_logprobs_serial_trace/OPPROF_20261210075742_JIVJXJMONBDJFPXA/trace.json` |

- 混合 trace 里能看到 `Warp 0` / `Warp_0` / `thread_sort_index`（SIMT）；
- 串行 trace 只有 `SCALAR / MTE2 / VECTOR / MTE3`，没有 Warp；
- 这两份是同一个 prompt_logprobs kernel、同一 shape（N=4096，K=4096），
  适合做同算子 A/B 截图；sinh 的纯 SIMD trace 是另一个算子的"无 SIMT"对照。

## 用 MindStudio 打开流水

1. MindStudio → Profiling → 导入/Open，选择 `data/sinh_*/OPPROF_*/`
   目录（或其中的 `trace.json` / `visualize_data.bin`）。
2. 看 **SCALAR / MTE2 / VECTOR / MTE3** 的时间线。
3. 推荐看 `core0.veccore0`：
   - 单缓冲：MTE2 → VECTOR → MTE3 基本顺序执行；
   - 多缓冲：MTE2 与 VECTOR、VECTOR 与 MTE3 有明显重叠。
4. 截图建议：两版用同一时间轴范围（约 0–35 µs）上下对比，并在图旁标注
   `Task Duration 54.936 µs` 与 `47.192 µs`。

> 本机 msopprof 的原始 `dump/`（约 17 MB/份）没有复制进来；如果需要更细的
> 设备侧数据，原始采集目录在：
> `sinh算子精度实战/msprof_simd_4096/` 与 `msprof_simd_pipe_4096/`。

## 关键数据

| 采集 | 版本 | Task Duration | Block Dim |
|---|---|---:|---:|
| `sinh_simd_4096` | 纯 SIMD 单缓冲 | 54.936 µs | 512 |
| `sinh_simd_pipelined_4096` | 纯 SIMD 多缓冲 | **47.192 µs** | 512 |
| `prompt_logprobs_hybrid_trace` | SIMD+SimtVF 混合 | 40.08 µs（msprof 单次） | 56 |
| `prompt_logprobs_serial_trace` | 同算子串行基线 | 52.27 µs（msprof 单次） | 56 |

> prompt 的两份是冷 L2 单次 launch，绝对时间和 `do_bench`
> （24.58/35.35 µs）不同，**只用来看 trace 结构，不要拿来做性能表**。

- 4096×4096 fp32，512 个 block，约 9 个 block/核；
- 多缓冲版每个 block 再切 2 个 64×256 子块，约 18 轮/核；
- 多缓冲 trace 有 212 个 MTE3、180 个 VECTOR、109 个 MTE2 事件；
  单缓冲各 113 个。

## 代码与章节对应

见 [`code/README.md`](code/README.md)；原始路径、行列号和所属章节都列在
那张表里。
