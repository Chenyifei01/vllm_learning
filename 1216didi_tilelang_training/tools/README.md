# 复现脚本

三个脚本都依赖本机已安装的 TileLang（源码树 `/home/y00936642/tilelang`）、
torch_npu 和一块可用的 Ascend NPU；`prompt_hybrid_bench.py` 还需要
`ops-tilelang` 源码。脚本里已经按本机历史口径把
`aclrtDeviceL2CacheFlush` patch 成 no-op（该调用在本机返回 207000）。

## 1. `simd_simt_bench.py`

复现 02 章"今日复测"的两组 SIMD/SIMT 对照：

```bash
cd /home/y00936642/tilelang
python -u /home/y00936642/vllm_learning/1216didi_tilelang_training/tools/simd_simt_bench.py
```

- vecadd：N = 2^30 fp32，SIMT vs SIMD；
- FP8 per-token 量化：8192 × 8192 fp32，SIMT vs SIMD。

## 2. `prompt_hybrid_bench.py`

复现 02 章 §2.2 的 prompt_logprobs 对照：同一份 kernel，只把尾部/gather 的
`T.SimtVF` 换成 `T.serial`，其余完全不变。

```bash
cd /home/y00936642/ops-tilelang
python -u /home/y00936642/vllm_learning/1216didi_tilelang_training/tools/prompt_hybrid_bench.py \
  --n 4096 --k 1024,4096
```

脚本会从 `ops-tilelang/src/.../prompt_logprobs_kernel.py` 读取当前源码，
在临时目录生成串行变体，两个 kernel 交替测 3 轮取中位数；输出逐位比较。
默认 `OPS_TILELANG_SRC=/home/y00936642/ops-tilelang/src`，可用
`--ops-src` 或环境变量覆盖。

## 3. `pipeline_sweep.py`

复现 03 章"stage 深度扫描"：

```bash
cd /home/y00936642/tilelang
python -u /home/y00936642/vllm_learning/1216didi_tilelang_training/tools/pipeline_sweep.py
```

- `tile=4096`，stages = 1/2/3/4；
- `tile=8192`，stages = 1/2；
- stages = 2，tile = 2048/4096/8192。

脚本按顺序运行，输出 `Task Duration` 与有效带宽。共享设备上请在
同一窗口内一次跑完，不要跨天比较绝对值。

注意：

- `pipeline_sweep.py` 默认 `N = 2^30` fp32，三块张量约 12 GiB；显存紧张时
  把脚本里的 `N` 改成 `2**28`，但同一轮扫描必须用同一个 N。
- `simd_simt_bench.py` 复用框架样例自带的 correctness check；`pipeline_sweep.py`
  只做性能扫描，正确性请先运行 `example_vecadd.py`。
- 三个脚本都依赖 `torch_npu` 和 `tilelang` 的 Ascend 构建。
