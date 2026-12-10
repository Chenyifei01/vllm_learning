# 原始性能采集

这里只放 msopprof 原始文件（8 个 CSV + `trace.json` + `visualize_data.bin`），
流水图请在 MindStudio 里打开后截图。`dump/`（设备侧二进制）没有复制；
需要更细的数据时用原始采集目录重采。

## sinh 4096×4096（SIMD 单缓冲 vs SIMD 多缓冲）

| 目录 | 版本 | 采集时间 | Task Duration | Block Dim |
|---|---|---|---:|---:|
| `sinh_simd_4096/OPPROF_20261210065354_SBOORAXDHUPMDJUL` | SIMD 单缓冲 | 2026-12-10 06:53 | 54.936 µs | 512 |
| `sinh_simd_pipelined_4096/OPPROF_20261210065536_ZKWAXMAUZRVCVEVJ` | SIMD 多缓冲 | 2026-12-10 06:55 | 47.192 µs | 512 |

- 条件：Ascend 950DT，4096×4096 fp32，block 128×256，sub_M=64，stages=2，
  56 AIV，1650 MHz。
- 每个 OPPROF 目录含 8 个 CSV、`trace.json`、`visualize_data.bin`。
- `trace.json` 里 pipe 事件用 `tid` 区分：`SCALAR` / `MTE2` / `VECTOR` /
  `MTE3`；`pid` 是 core 名，例如 `core0.veccore0`。
- 推荐看 `core0.veccore0`：
  - 单缓冲：约 0–33.4 µs，9 个 tile，MTE2→VECTOR→MTE3 顺序；
  - 多缓冲：约 0–29.8 µs，9 个 tile、2 子块/块，MTE2/VECTOR/MTE3 重叠。
- 事件数：单缓冲 113/113/113/113；多缓冲 MTE3 212、VECTOR 180、MTE2 109。
- 采样命令见 `sinh算子精度实战/perf_data/README.md`。

## prompt_logprobs 混合 vs 串行标量

`prompt_hybrid_ab.csv` 是 02 章 §2.2 的受控 A/B 数据：

| N | K | SIMD+串行标量 | SIMD+SimtVF | 加速比 |
|---:|---:|---:|---:|---:|
| 4096 | 1024 | 17.57 µs | 8.01 µs | 2.19× |
| 4096 | 4096 | 35.35 µs | 24.58 µs | 1.44×（复测 1.33×） |

复现脚本：`assets/code/prompt_hybrid_bench.py`（或 `tools/` 同名脚本）。

## 用 MindStudio 看图

1. Import 选择对应 `OPPROF_*` 目录。
2. 打开 Timeline / Pipe 视图，确认 SCALAR/MTE2/VECTOR/MTE3 四条泳道。
3. 两版用同一时间轴（约 0–35 µs）截图，便于对比"顺序"和"重叠"。
4. 截图时把 `Task Duration`、`Block Dim`、core 名一起截进去。

> 如果需要原始 `dump/`（约 17 MB/份），在
> `sinh算子精度实战/msprof_simd_4096/` 和 `msprof_simd_pipe_4096/`；
> 或按 `perf_data/README.md` 的命令重新采集。
