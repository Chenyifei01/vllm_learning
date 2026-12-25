# FP4 字节布局与 CUDA 对照

## 结论与证据范围

当前开发容器没有 NVIDIA 设备节点，PyTorch 的 `torch.version.cuda` 为 `None`，也没有可用的 `nvidia-smi` 或 `nvcc`。对照脚本的 CUDA C++ 代码经 NVRTC 离线编译通过。GPU 运行、CUDA 逐位精度和 CUPTI 计时仍待实机验证。检索本地 TileLang、vLLM、vLLM Ascend、ops-tilelang 和本学习仓库中的 benchmark、报告及 CSV，并查询公开实现后，未找到可复用且满足本次位序、访问量、轮换与计时要求的 B200 数据。

下表留空的项目待同形状实测填入。每个方向的 `N` 均指展开后的逻辑编码总数，读写列只计 API 输入输出。不得从 GEMM 或融合量化时间推导 Pack 的单独时间，也不能据此判断哪种设备更快。

| CUDA 版本 | 方向 | 逻辑读 B | 逻辑写 B | 设备 µs | GB/s | TB/s | 峰值占比 | 每次实测发射数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch V0 | Pack | N | N/2 | | | | | |
| PyTorch V0 | Unpack | N/2 | N | | | | | |
| 原生 CUDA | Pack | N | N/2 | | | | | |
| 原生 CUDA | Unpack | N/2 | N | | | | | |

## TileLang 官方参考与 API 取舍

代码锚点是 [tile-ai/tilelang 的 37d663969cb19b93581e3c84dfe50c37fb811b8d](https://github.com/tile-ai/tilelang/commit/37d663969cb19b93581e3c84dfe50c37fb811b8d)。另取调研时上游 [66134e0e2dd8b3b03f62b454f4d98403036c3dcf](https://github.com/tile-ai/tilelang/commit/66134e0e2dd8b3b03f62b454f4d98403036c3dcf) 的两个指定参考文件，比对两份源码的 SHA-256，逐文件一致。

| 入口 | 输入 | 输出与行为 |
| --- | --- | --- |
| [DeepSeek V4 的 `_pack_fp4_nibbles`](https://github.com/tile-ai/tilelang/blob/37d663969cb19b93581e3c84dfe50c37fb811b8d/examples/deepseek_v4/act_quant.py#L233-L246) | 文档约定 `uint8[M,K]`，K 为偶数，值域 0 至 15 | PyTorch 视图拆为两路，每路取低四位，偶数位置写低位，奇数位置写高位。返回 `uint8[M,K/2]` |
| [NVFP4 的 `pack_fp4_e2m1_codes`](https://github.com/tile-ai/tilelang/blob/37d663969cb19b93581e3c84dfe50c37fb811b8d/examples/dequantize_gemm/quantize/nvfp4.py#L141-L156) | 显式校验 `uint8[M,K]`，K 为偶数 | PyTorch 按 2 跨步切片，掩码与位序相同。用 `view(torch.int8)` 解释相同字节，返回 `int8[M,K/2]` |
| [NVFP4 的 `decode_packed_fp4_e2m1`](https://github.com/tile-ai/tilelang/blob/37d663969cb19b93581e3c84dfe50c37fb811b8d/examples/dequantize_gemm/quantize/nvfp4.py#L159-L177) | 约定 `int8/uint8[M,K/2]`，如指定 `cols` 必须等于 K | 先按无符号字节取两码，再查 16 项 E2M1 表写回 `float32[M,K]`，包含数值解码 |

这里的 Pack 和 Unpack 保留原始四位编码，特别是正零 `0x0` 和负零 `0x8`。例如 `0x80` 以 int8 读取是负值，先按 uint8 看待同一字节，再拆出 `[0x0, 0x8]`，即可避免有符号右移带来的符号扩展。Pack 统一返回 uint8，使用者如需 int8 可在输出上做同宽的 dtype 视图。把批次和头数等前导维合并，配对仍在每行内完成，因为 K 为偶数。奇数 K 直接拒绝，避免额外传递原宽度。

上述三段参考均包含多次 PyTorch 操作。另有两种真正的 TileLang CUDA 内核可用来核对布局。

- [DeepSeek V4 的 `fp4_quant_kernel`](https://github.com/tile-ai/tilelang/blob/37d663969cb19b93581e3c84dfe50c37fb811b8d/examples/deepseek_v4/act_quant.py#L112-L183) 输入 BF16，默认按每 32 个值计算缩放、裁剪和转换。量化结果物理 dtype 为 `float4_e2m1fn_x2`，另外返回 FP32 缩放。
- [SM120 的 TileLang NVFP4 量化内核](https://github.com/tile-ai/tilelang/blob/37d663969cb19b93581e3c84dfe50c37fb811b8d/maint/gemm/gemm_sm120/tilelang_nvfp4_quantizer.py#L66-L125) 由各 lane 处理两个相邻 BF16 值，按 16 个值归约，量化后将两个编码合为 int8，同时写出重排后的缩放。两种内核的输入、附加输出和指令量都与原始编码打包有差异，故排除其性能数字。

## 其他实现如何交叉验证

- [DeepSeek V4 Flash 的模型转换脚本](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/convert.py#L17-L38)（[版本 2b88d47](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/commit/2b88d470ff9b52df7e87bbe5887ff786b77f676a)）中 `cast_e2m1fn_to_e4m3fn` 从 int8 视为 uint8 后先低后高查表，后续再处理缩放和 FP8 转换。这里仅借鉴位序。
- [CUDA Math API 的 FP4 转换函数](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP4__MISC.html) 包括浮点数到 FP4x2 的舍入和饱和转换。已给定原始编码时，无需经过任何浮点转换。
- [CUTLASS 的 `SubbyteReference`](https://github.com/NVIDIA/cutlass/blob/3608c7be74ef2b3e3710a14b732470a570fe33bb/include/cutlass/subbyte_reference.h#L432-L457) 演示如何按位宽及偏移读写小于一字节的元素。4 位元素的相邻偏移落在位 0 和位 4。批量处理时，单个线程独占整个输出字节，避免两个线程分别更新同一字节。
- [Triton 的 `MXFP4Tensor` 工具](https://github.com/triton-lang/triton/blob/957fe92afcfb25412ac09ffb2a7aed7ae1911f33/python/triton/tools/mxfp.py#L150-L214) 也采用偶低奇高，解包时先取低位再交错。该 PyTorch 工具假定合法编码，奇数长度会补零，解包时需要 `original_shape`。本算子沿用 TileLang 的偶数宽度契约，并对任意输入字节先截取低四位。

## 测试形状出处

两个指定文件中的 PyTorch 辅助函数没有独立的吞吐量 benchmark。以下形状复用调用方、测试或 GEMM 操作数的尺寸，只生成 uint8 原始编码来测试布局，不执行原模型。

| 逻辑行数 × 宽度 | 对应来源 |
| --- | --- |
| 256 × 1024 | [DeepSeek V4 默认 FP4 激活测试](https://github.com/tile-ai/tilelang/blob/37d663969cb19b93581e3c84dfe50c37fb811b8d/examples/deepseek_v4/act_quant.py#L324-L366) 使用分组 32，另有 128 × 512 回环测试 |
| 8192 × 512 | [DeepSeek V4 稀疏注意力 CLI 默认参数](https://github.com/tile-ai/tilelang/blob/37d663969cb19b93581e3c84dfe50c37fb811b8d/examples/deepseek_v4/sparse_attn_fwd_sm90.py#L225-L276) 中 KV 为 `[1,8192,512]`，合并前两维 |
| 2048 × 2048 | [SM120 NVFP4 blockscaled GEMM 默认 M、N、K](https://github.com/tile-ai/tilelang/blob/37d663969cb19b93581e3c84dfe50c37fb811b8d/maint/gemm/gemm_sm120/benchmark_sm120_nvfp4_blockscaled_gemm.py#L729-L739) 均为 2048，取逻辑 A 的 M × K |
| 4096 × 4096 | [Hopper MXFP4 GEMM 回归](https://github.com/tile-ai/tilelang/blob/37d663969cb19b93581e3c84dfe50c37fb811b8d/examples/dequantize_gemm/example_dequant_gemm_bf16_mxfp4_hopper.py#L539-L561) 的逻辑 B 为 N × K，已经在主形状中 |

## 原生 CUDA 对照如何工作

[cuda_benchmark.py](cuda_benchmark.py) 只依赖 Python 3.10 及以上版本、CUDA 版 PyTorch、NumPy、匹配 CUDA 的 CuPy 和可用的 CUPTI。用 [CuPy RawModule](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawModule.html) 编译 `fp4_codes<false>` 和 `fp4_codes<true>`，设计为每个方向每次调用发射一个内核，运行时还会核对实际发射数。DLPack 共享输入输出，CuPy 与 PyTorch 使用同一 CUDA 流。

1. 每个线程处理八对原始编码。Pack 一次读 16 字节 `uint4`，按两个 32 位字一组，用 [`__byte_perm`](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html) 的选择器 `0x6420` 和 `0x7531` 分别得到偶数路、奇数路。选择器从最低位向高位读。用 `0x0f0f0f0f` 遮住各字节高四位，奇数路左移四位后合并，最终写出 8 字节 `uint2`。
2. Unpack 一次读 `uint2`，每个 32 位字分别按字节取低、高四位。逻辑右移四位后仍需掩码，以去掉相邻字节移入的位。选择器 `0x5140` 和 `0x7362` 将两路交错为原序，最终写 `uint4`。
3. 地址未对齐或剩余不足八对时，同一内核按单个字节对限定读写。起始地址按 64 位索引计算，两个方向均无全量临时张量。

## 两端的 PyTorch V0 基线

两端均使用 uint8、相同的偶低奇高布局和预分配输出。两种写法在整个输入域逐位等价。

- [CUDA V0](cuda_benchmark.py) 保留字面量移位。Pack 将奇数位置的编码取低四位后左移 4 位，Unpack 用无符号右移 4 位取高四位。
- [NPU V0](benchmark.py) 在计时前创建两个零维 uint8 设备张量 `mask=15` 和 `base=16`。Pack 计算 `(even & mask) | ((odd & mask) * base)`，最大乘积为 240，不会溢出。Unpack 用 `data & mask` 和 `torch.div(data, base, rounding_mode="trunc")` 取两路。输入非负，向零取整等价于无符号右移 4 位。

在 NPU 上试用字面量 `<< 4` 和 `>> 4` 时，采集到的向量核（AIV）任务序号出现间隙，并观察到明显的主机等待。仅累加 AIV 时延会漏掉间隙中的非 AIV 工作，因此 NPU 基线采用设备标量与整数乘除。两端执行的指令和框架发射路径不同，NPU 实际发射数由 msprof 核验，CUDA 发射数待实机上用 CUPTI 核验，不能从一端推算另一端。各自相对 V0 的加速比只用于衡量平台内收益。跨平台时应对照独立内核的绝对设备时间和有效带宽。

按 CUDA V0 的每项表达式单独物化中间张量计算，Pack 的访存约为读 `2.5N`、写 `2N` 字节，Unpack 约为读 `2N`、写 `2N` 字节。缓存、访存事务对齐和框架融合会改变物理流量，具体应以硬件计数器为准。有效带宽仍统一使用 `1.5N`。

## 复现与验收

从学习仓根目录运行下列命令。CPU 核验不要求有 GPU。

```bash
cd quant_fp4_pack
python -B cuda_benchmark.py --check-cpu
ruff check cuda_benchmark.py
ruff format --check cuda_benchmark.py
```

在有 CUDA 设备的环境中单独运行该脚本。先按设备厂商规格填写单卡峰值，单位是十进制 GB/s。脚本以独占创建模式写 CSV，重复运行时换一个文件名。

```bash
read -rp '单卡峰值带宽 GB/s > ' PEAK_GBPS
python -B cuda_benchmark.py --peak-gbps "$PEAK_GBPS" --shape 1024 8194 --output cuda_smoke.csv
python -B cuda_benchmark.py --peak-gbps "$PEAK_GBPS" --output cuda_latencies.csv
```

- 源码先由 NVRTC 编译，再逐字节检查所有 65,536 个输入对与 256 个 packed 值，并检查 1 至 15 对的短尾和一字节偏移。每个形状先对一个完整输入槽做独立 CPU 整除、取余 Golden 校验，检查源数据保持原样。
- 每次配对实验预分配相同的输入和输出供两个实现复用。槽位数为 `ceil(512 MiB / 单次输入字节数)`。初始预热 `max(40, 槽位数)` 次，另用 3 次调用核准每次发射数。两次配对实验各七轮，交替执行顺序。
- CUDA 默认对齐 [NPU 脚本](benchmark.py) 的 `--prime` 模式。每轮、每个版本先从槽 0 到末槽完整遍历至少 512 MiB 输入一次，减少前一个版本缓存状态的影响。紧接着从槽 0 重新开始，循环计时 `max(40, 槽位数)` 次。两段在同一条流上连续采集，按设备时间戳排序并核对总发射数，再剔除前 `槽位数 × 每次发射数` 条记录。CSV 中的 `launches`、`repeats` 和时延均只统计计时段。
- 从 Kineto 导出的 CUPTI 记录中合计设备 kernel 时间并除以调用次数，排除主机发射间隙，记录逐轮均值、发射总数和每次发射数。若没有有效记录、计数不符、出现多个设备流或意外复制，则中止测量。脚本报告 14 轮均值的中位数和最小、最大值。
- 输出 `effective_gbps = 1.5 × N / latency_us / 1000`，再除以 1000 得 TB/s。占比用各自单卡峰值作分母，Ascend 950DT 固定为 4000 GB/s。各卡按相同逻辑形状和方向对齐后才能比较设备时间、有效带宽与发射数。

### 当前可复核结果

- `--check-cpu` 与 Ruff 通过。将 NPU、CUDA 两份脚本的 V0 函数放在 CPU 上逐一核对，65,536 对输入与 256 个 packed 值均逐字节匹配独立整数 Golden，输入保持原样。另在 CPU 抽取官方 PyTorch 参考函数运行，两份 Pack 对所有原始字节对逐字节匹配独立 Golden。`decode_packed_fp4_e2m1` 分别用 int8 和 uint8 测试全部 packed 字节，对照先拆码再查 E2M1 表的 FP32 字节结果，包含负零，全部一致。
- 取 [NVIDIA CUDA 12.9.1 公开清单](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.1.json) 对应的 NVRTC 12.9.86 并核对归档 SHA-256，对脚本内原生 CUDA 源码做离线编译，`sm_80`、`sm_90`、`sm_100` 均成功生成 CUBIN。另用 C++ 在 CPU 模拟字节选择器与线程索引，40 组长度和偏移组合通过地址和未定义行为检查。这些检查只覆盖代码生成及位运算逻辑。
- 未指定 CPU 模式时，本容器内脚本因缺少 CUDA 设备与 CUDA PyTorch 返回退出码 2，未写入任何性能数据。GPU 流交互、发射数和运行性能均待验证。
