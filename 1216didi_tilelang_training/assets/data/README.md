# 原始性能采集

这里只放 msopprof 原始文件（8 个 CSV + `trace.json` + `visualize_data.bin`），
流水图请在 MindStudio 里打开后截图。`dump/`（设备侧二进制）没有复制；
需要更细的数据时用原始采集目录重采。

## 你要的两类 trace（同算子）

| 类型 | 目录 | 说明 |
|---|---|---|
| **同算子纯 SIMD** | `prompt_logprobs_pure_simd_trace/OPPROF_.../trace.json` | 同一个 prompt_logprobs：整行 `logprobs` 读入 UB，SIMD mask select 取值；**0 个 Warp 事件** |
| **同算子 SIMD/SIMT 混合** | `prompt_logprobs_hybrid_trace/OPPROF_.../trace.json` | 同一个 prompt_logprobs：SIMD 扫描 + `T.SimtVF` 尾/gather；有 `Warp 0` / `Warp_0` / `thread_sort_index` |
| 同算子串行标量基线（可选对照） | `prompt_logprobs_serial_trace/OPPROF_.../trace.json` | 同一个 kernel，尾/gather 换成 `T.serial`；0 个 Warp 事件 |
| 另一个算子的纯 SIMD 示例 | `sinh_simd_4096/OPPROF_.../trace.json` | `sinh_simd.py`；0 个 Warp 事件，只作为"完全无 SIMT"的补充 |
| 纯 SIMD + 多缓冲 | `sinh_simd_pipelined_4096/OPPROF_.../trace.json` | 仍是纯 SIMD，只是开了多缓冲 |

> 前三个是**同一个算子、同一个 shape**（N=4096，K=4096），适合做同功能 A/B
> 截图；sinh 的两份是另一个算子，只用于展示无 SIMT / 多缓冲的对照。

## prompt_logprobs：纯 SIMD vs 混合 vs 串行

| 目录 | 版本 | msprof 单次 | do_bench | Block Dim | trace 特征 |
|---|---|---|---:|---:|---|
| `prompt_logprobs_pure_simd_trace/OPPROF_20261210081836_WTCNWUZYPQJGRJQC` | 纯 SIMD（整行读 + mask select） | 81.68 µs | **75.55 µs** | 56 | VECTOR 910 / MTE2 790，0 Warp |
| `prompt_logprobs_hybrid_trace/OPPROF_20261210075640_OKTYIOALNZOBPOHM` | SIMD+SimtVF | 40.08 µs | **23.88 µs** | 56 | Warp/SIMT 事件 106 个 |
| `prompt_logprobs_serial_trace/OPPROF_20261210075742_JIVJXJMONBDJFPXA` | SIMD+serial 标量 | 52.27 µs | 35.35 µs（早前） | 56 | 0 Warp |

- **同算子、同输出（逐位相等）**：纯 SIMD 75.55 µs vs 混合 23.88 µs，
  纯 SIMD 慢 **3.16×**。
- 纯 SIMD 为了避开数据相关标量 gather，必须把整行 `logprobs` 读进 UB 再做
  mask select，MTE2 和 VECTOR 事件都大幅增加；这就是它慢的原因。
- msprof 是冷 L2 单次 launch，绝对时间和 `do_bench` 不同；**截图看 trace
  结构，性能表用 `do_bench`**。

- 条件：Ascend 950DT，N=4096，K=4096，56 AIV；msprof 单次 launch（冷 L2），
  所以绝对时间和 `do_bench` 的 24.58/35.35 µs 不同，**只用于看 trace 结构**。
- 截图建议：同一时间轴，混合版能看到 SIMT/Warp 泳道；串行版这段工作在
  SCALAR 泳道里。
- 采集脚本：`assets/code/prompt_logprobs_trace.py --mode hybrid|serial`。
- 采集命令：
  ```bash
  msprof op --output=... --kernel-name=_get_prompt_logprobs_tensor_ascend_kernel \
    --aic-metrics=Default,PipeTimeline \
    python assets/code/prompt_logprobs_trace.py --mode hybrid --n 4096 --k 4096
  ```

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
