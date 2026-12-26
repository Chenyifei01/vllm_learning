# Ascend 950DT 上的 FP4 原码打包与解包

**先读算法**　[两个 FP4 编码怎样装进一个字节？从位运算到 Ascend 950 的四槽流水](algorithm.md) 只讲 PR #188 的打包实现和 `msopprof` 数据。下文保留早期打包与解包的配对实验。

`quant_fp4_pack` 将相邻两个字节各自的低四位合成一个字节，`quant_fp4_unpack` 将其恢复为有序的四位编码。适用于已量化的权重或 KV 缓存。两者不做浮点量化、尺度计算或 E2M1 数值解码。

[原始 trace.json](trace.json) · [PR 配图与图注](trace.md) · [调度表](design.md#最终调度表) · [算子提交 cd8695b](https://gitcode.com/Will_09/ops-tilelang/commit/cd8695ba45fced745a01704cc8e6043480c2c5a8)

## Pack 流水

![8192×8192 Pack 的流水时间线与局部放大](trace.png)

56 个向量核调度，采样覆盖其中 12 个核。绿色的 MTE2 持续搬入数据，紫色的 VECTOR 分块计算，橙色的 MTE3 将结果写回。12 个采样核可见向量忙时的 **96.7% 与搬运重叠**。图中展示时长接近中位数的一个核。Unpack 采样缺少部分活动记录，因此只展示 Pack。插桩采样用于分析重叠，性能数字来自单独计时。

## 六个性能用例

形状表示展开后的编码数量。每个形状测两个方向。1024×1024 时两个方向都在一轮内完成。1024×1536 时 Pack 使用 16,384 对单槽分块，Unpack 已开始多槽流水。8192×8192 用来观察持续搬运带宽。

| 编码形状 | Pack µs | Pack TB/s | Unpack µs | Unpack TB/s |
|---|---:|---:|---:|---:|
| 1024×1024 | 1.8435 | 0.8532 | 1.8469 | 0.8516 |
| 1024×1536 | 2.0455 | 1.1534 | 2.0394 | 1.1569 |
| 8192×8192 | 33.5238 | 3.0027 | 32.7027 | 3.0781 |

[逐轮记录](assets/timings.csv)来自送审实现与旧草稿的公开接口配对测量。两版都接收返回值。每次换版预热一圈，输入地址轮换至少 512 MiB，每轮至少 44 次调用。两组各 7 轮交替发射顺序，取 14 个设备时延轮均值的中位数。表中使用 `final`，`draft` 仅供同批对照。计时取自 msprof 的 AIV 事件，不含 Python 和分配开销。计时版本为 `4b7a96e`，后续 `cd8695b` 只精简了测试形状。

8192² 的逻辑流量为 96 MiB。按 4 TB/s 计算，Pack 与 Unpack 分别达到 **75.07% 和 76.95%**。80% 目标要求时延不超过 31.457 µs。仓库计时器在刷新 L2 时[报错 207000](standard_benchmark.md)，这些独立测量没有作为仓库标准基线。

### 8192×8192 独立对照

[两组逐轮数据](assets/comparisons.csv)各自按 14 个轮均值取中位数。下表每行只比较同批测量的两个实现。两组均使用 56 个向量核的设备，计时口径与上方的流水采集分开。

| 计时方式 | 对照实现 | Pack 对照 → TileLang（µs） | Unpack 对照 → TileLang（µs） |
|---|---|---:|---:|
| `public_api`，每轮 44 次 | PyTorch NPU 多算子 | 268.0069 → 34.2325 | 144.1485 → 33.4117 |
| `preallocated`，每轮 48 次 | 手写 AscendC 队列版 | 34.8132 → 34.4931 | 33.3144 → 33.0829 |

第一组通过返回值接收输出。PyTorch 使用按位与、乘法和按位或打包，用按位与、整除和堆叠解包。每次调用的 AIV 任务数分别由 6 和 4 降为 1。第二组在相同地址轮换预分配的输入和输出，Pack 每块 19,456 对、四槽，Unpack 每块 10,240 对、八槽。CSV 中的 `input_slots` 表示输入地址数，`order` 保留原实验的执行次序。第二组仅摘录分块和槽数相同的对照，序号可能不连续。

## 调用

调用方预先选好设备并传入连续 ND 张量。Pack 接受末维为偶数的 uint8，偶数位置写低四位。Unpack 接受 uint8 或 int8，两者都返回独立分配的 uint8。送审接口只通过返回值输出。位序、负零及尾块约束见[设计说明](design.md)。

```python
import torch
import torch_npu
import cann_ops_tilelang as ops

x = torch.tensor([[0x01, 0x02, 0x0A, 0x0F]], dtype=torch.uint8, device="npu")
packed = ops.quant_fp4_pack(x)
out = ops.quant_fp4_unpack(packed.view(torch.int8))
assert packed.cpu().tolist() == [[0x21, 0xFA]]
assert torch.equal(out, x)
```

## 复现

在已配置 CANN、PyTorch NPU 与 TileLang 的终端进入本目录，设置 `OPS_REPO` 为 ops-tilelang 检出目录。硬件为 Ascend 950DT，使用 56 个向量核。适用 Python 3.12、PyTorch 与 torch_npu 2.10、TileLang 0.1.16。请将原始采集和构建产物保存在仓库外，计时与流水采集分开运行。

```bash
notes=$PWD
repo=${OPS_REPO:?请设置 OPS_REPO}
run=$(mktemp -d)
mkdir -p "$run/cache" "$run/logs" "$run/results"
export ASCEND_WORK_PATH="$run/logs" ASCEND_PROCESS_LOG_PATH="$run/logs"
export TILELANG_CACHE_DIR="$run/cache"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$repo/src:$repo:$notes:${PYTHONPATH:-}"
unset OPS_TILELANG_NUM_VECTOR_CORES TILELANG_DEFAULT_TARGET TILELANG_EXECUTION_BACKEND

cd "$repo"
testfile=tests/quant/test_quant_fp4_pack.py
OPS_TILELANG_TEST_LEVEL=2 python -m pytest "$testfile" -m 'not benchmark' -v
TILELANG_DEFAULT_TARGET=pto OPS_TILELANG_TEST_LEVEL=2 python -m pytest "$testfile" -m 'not benchmark' -v
python -m pytest "$testfile" -m benchmark --run-benchmark -v --tb=short
```

另可使用下列独立脚本。默认计时覆盖上表六项，`current` 调用已安装的公共算子，`V0` 是 PyTorch NPU 多算子对照。历史草稿和当前入口的配对数据单独保留。流水复现命令见[配图说明](trace.md#复现)。

```bash
cd "$run/results"
python "$notes/correctness.py" --output correctness_ascendc.csv
TILELANG_DEFAULT_TARGET=pto python "$notes/correctness.py" --output correctness_pto.csv
python "$notes/benchmark.py" --prime --versions V0 current --output six_cases.csv
```

送审版在 Auto 和 PTO 各有 69 项功能检查通过。独立脚本另测 15 个形状、两个方向，逐字节验证返回值并检查输入和输出保护区，[30 组结果](assets/correctness.csv)均无差异。功能检查范围大于性能用例范围。

## 历史调优资料

以下资料保留最初的 13 个形状、7 个实现及预分配输出的测量口径。历史表中 `current` 对应当时的草稿。用新接口重跑时，`current` 的输出由算子分配。

- [优化过程](optimization.md) · [原始表格](tables.md) · [逐轮时延](latencies.csv) · [相对 V1 的汇总](results.csv)
- [搜索结果](sweeps.csv) · [逐轮记录](sweeps/) · [实验实现](variants.py)
- [CUDA 语义与验证条件](cuda.md) · [CUDA 对照脚本](cuda_benchmark.py)

仅在复现历史形状清单时使用以下命令。运行前进入空的结果目录。

```bash
cd "$run/results"
python "$notes/benchmark.py" --historical-shapes --prime --versions V0 V1 V2 V3 V4 V5 current --output latencies.csv
python "$notes/summarize.py" latencies.csv --baseline V1 --output results.csv > detailed.md
python "$notes/make_tables.py" latencies.csv > tables.md
python "$notes/replay_sweeps.py" sweeps
python "$notes/replay_sweeps.py" sweeps --run
python "$notes/combine.py" > sweeps.csv
```

`replay_sweeps.py` 从已验证的原始表读取形状、方向和版本顺序。历史 paired 的 current 使用 V5 候选重建，因此可复现相同调度，Python 调用路径会与旧版本不同。可用 `--only prime confirm` 按名称选择子集。所有时延均以当前设备重新测量为准。

```bash
cd "$run/results"
shapes=(8192x8192 32x4096 256x1024 4096x1024 65536x128 4096x4096)
python "$notes/inspect_kernel.py" --versions V1 V2 V3 V4 V5 current --shapes "${shapes[@]}" --output asm_ascendc
TILELANG_DEFAULT_TARGET=pto python "$notes/inspect_kernel.py" --versions current --shapes "${shapes[@]}" --output asm_pto
python "$notes/inspect_kernel.py" --versions mixed word16 word32 unroll2 unroll4 --shapes 8192x8192 --output asm_candidates
msopprof --output "$run/hardware" --aic-metrics=Memory,MemoryUB,L2Cache,PipeUtilization \
  --launch-count=2 --warm-up=0 python "$notes/profile_pair.py"
python "$notes/counters.py" "$run/hardware" --output counters.csv
python "$notes/cuda_benchmark.py" --check-cpu
cd "$repo"
python -m build --no-isolation --outdir "$run/build"
```

历史精度和编译证据还包括 [Auto 校验](correctness_ascendc.csv)、[PTO 校验](correctness_pto.csv)、[图事件](graph_events.csv)、[Auto 反汇编统计](assembly_ascendc.csv)、[PTO 反汇编统计](assembly_pto.csv)和[逐核硬件计数](counters.csv)。旧草稿为 `dda1f94`，仅用于追溯旧版本。当前接口与图模式约束见[包装与编图](design.md#包装与编图)。

### 相关算子回归

[回归清单](regression_cases.txt)覆盖 E2M1 回转、E2M1 到 E4M3 的无损块转换及 BF16 到 E2M1 的分块转换。复查这些相邻算子可执行下列命令。

```bash
cd "$repo"
mapfile -t cases < "$notes/regression_cases.txt"
OPS_TILELANG_TEST_LEVEL=0 python -m pytest -v --tb=short "${cases[@]}"
```
