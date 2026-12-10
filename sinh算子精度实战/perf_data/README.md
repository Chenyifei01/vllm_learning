# sinh 性能采集数据（msopprof）

本目录保存四份采集：1024×1024 的 SIMD/SIMT 基线两份，以及 4096×4096 的
SIMD/SIMD 多缓冲流水两份。后者是为了让流水图有足够多的迭代轮次。

## 1024×1024 基线（对应 `sinh_simd.py` / `sinh_simt.py`）

| 目录 | 版本 | 采集时间 | Task Duration |
|---|---|---|---|
| `simd/OPPROF_20261208090722_NDSGOCRXBMAXWPPA` | 显式 SIMD | 2026-12-08 09:07 | 7.558 us |
| `simt/OPPROF_20261208090851_SUCTMGVPQGUGVFZD` | SIMT | 2026-12-08 09:08 | 10.153 us |

采集命令（两个脚本的默认 M/N 已改为 4096，复现 1024 基线要显式传参）：

```bash
msprof op --output=msprof_push_simd --kernel-name=main_kernel \
  --aic-metrics=Default,PipeTimeline python sinh_simd.py --m 1024 --n 1024
msprof op --output=msprof_push_simt --kernel-name=main_kernel \
  --aic-metrics=Default,PipeTimeline python sinh_simt.py
```

条件：Ascend 950DT，1024×1024 fp32，tile 128×256，32 个 block，主频 1650 MHz。

## 4096×4096 流水采集（只含 SIMD 与 SIMD 多缓冲）

512 个 block / 56 AIV ≈ 9.1 个 block/core；多缓冲版每个 block 再切 2 个
64×256 子块，约 18 轮/核。trace 里多缓冲版有 212 个 MTE3、180 个 VECTOR、
109 个 MTE2 事件，单缓冲版各 113 个——流水重叠在时间线上明显可见。

| 目录 | 版本 | 采集时间 | Task Duration | Block Dim |
|---|---|---|---|---|
| `simd_4096/OPPROF_20261210065354_SBOORAXDHUPMDJUL` | `sinh_simd.py --m 4096 --n 4096` | 2026-12-10 06:53 | 54.936 us | 512 |
| `simd_pipelined_4096/OPPROF_20261210065536_ZKWAXMAUZRVCVEVJ` | `sinh_simd_pipelined.py --m 4096 --n 4096` | 2026-12-10 06:55 | 47.192 us | 512 |

| 指标（`PipeUtilization.csv` 均值） | SIMD 单缓冲 | SIMD 多缓冲 |
|---|---:|---:|
| Task Duration | 54.936 us | **47.192 us** |
| `aiv_time(us)` | 5.219 | **4.429** |
| `aiv_vec_time(us)` | 1.281 | 1.319 |
| `aiv_mte2_time(us)` | 2.702 | 3.008 |
| `aiv_mte3_time(us)` | 1.071 | 1.037 |

采集命令：

```bash
msprof op --output=msprof_simd_4096 --kernel-name=main_kernel \
  --aic-metrics=Default,PipeTimeline python sinh_simd.py --m 4096 --n 4096 --no-source
msprof op --output=msprof_simd_pipe_4096 --kernel-name=main_kernel \
  --aic-metrics=Default,PipeTimeline python sinh_simd_pipelined.py --m 4096 --n 4096 --no-source
```

条件：Ascend 950DT，4096×4096 fp32，block 128×256，sub_M=64，stages=2，
1650 MHz。只采集这两个 SIMD 版本，不含 SIMT/persistent。

## 关键数据

| 指标 | SIMD | SIMT |
|---|---|---|
| Task Duration | 7.558 us | 10.153 us |
| AIV time 均值 | 6.000 us | 8.854 us |
| vec 占用 `aiv_vec_ratio` | 21.4% | 38.4% |
| 其中 SIMD-VF `aiv_vec_vf_ratio` | 21.2% | 0 |
| 其中 SIMT-VF `aiv_vec_simt_vf_ratio` | 0 | 39.1% |
| MTE2 占用 | 35.7% | 27.0% |
| MTE3 占用 | 25.6% | 16.5% |
| 标量占用 | 6.6% | 8.1% |

SIMT 的计算同样占用 vector pipe，只是计在 `aiv_vec_simt_vf_ratio`；
它的 vector 占用比 SIMD 高，因为 `float2` 每线程只做 2 lane、`expf` 也不是
一次 64 lane，指令效率更低。

## 目录内容

- 8 个 CSV：`PipeUtilization` / `ArithmeticUtilization` / `Memory` / `MemoryUB` /
  `MemoryL0` / `L2Cache` / `ResourceConflictRatio` / `OpBasicInfo`；
- `trace.json`：SCALAR / MTE2 / VECTOR / MTE3 时间线，SIMT 还含 Warp 级线程时间线；
- `visualize_data.bin`：MindStudio 导入用。
- 原始 `dump/`（设备侧二进制，约 17 MB/份）未提交，需要时重新采集即可。

## 采信前先对账

设备被其它 NPU 任务占用时，msopprof 偶发只采到时间线、PMU 计数全被清零：
`PipeUtilization.csv` 里除 `aiv_time(us)` 外全是 0，但 `trace.json` 中
VECTOR / MTE2 / MTE3 明明有区间长度。例如
`msprof_simd/OPPROF_20261208085809_TATXNSAUTMQJFNFL` 就是这样一份坏数据
（trace: VECTOR 1.281 us、MTE2 2.164 us，CSV 全 0）。

采信标准：`PipeUtilization.csv` 的 `aiv_vec_time / aiv_mte2_time / aiv_mte3_time`
应与 `trace.json` 对应 pipe 的区间长度一致（本目录各份都已核对通过）。
对不上就作废重跑，不要照着填表。
