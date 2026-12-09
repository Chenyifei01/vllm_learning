# 复现脚本

两个脚本都依赖本机已安装的 TileLang（源码树 `/home/y00936642/tilelang`）、
torch_npu 和一块可用的 Ascend NPU。脚本里已经按本机历史口径把
`aclrtDeviceL2CacheFlush` patch 成 no-op（该调用在本机返回 207000）。

## 1. `simd_simt_bench.py`

复现 02 章"今日复测"的两组 SIMD/SIMT 对照：

```bash
cd /home/y00936642/tilelang
python -u /home/y00936642/vllm_learning/1216didi_tilelang_training/tools/simd_simt_bench.py
```

- vecadd：N = 2^30 fp32，SIMT vs SIMD；
- FP8 per-token 量化：8192 × 8192 fp32，SIMT vs SIMD。

## 2. `pipeline_sweep.py`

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
- 两个脚本都依赖 `torch_npu` 和 `tilelang` 的 Ascend 构建。
