# 仓库标准计时器失败记录

## 送审版 cd8695b

执行下方同一条 pytest 命令，实际收集 75 项，排除 69 项功能用例，选中 6 项 benchmark。Pack 与 Unpack 各自覆盖 1024×1024、1024×1536 和 8192×8192。所有用例均完成计时前的 CPU 逐字节核验，随后在计时器刷新 L2 时失败，退出码为 1。

```text
tests/quant/test_quant_fp4_pack.py:380: in test_quant_fp4_benchmark
    time_us = benchmark_timer(lambda: op(x))
RuntimeError: aclrtDeviceL2CacheFlush failed: 207000
```

运行环境不支持该刷新操作。没有改动仓库计时器或手写性能基线。[独立设备测量](assets/timings.csv)采用轮换输入，口径见[说明](README.md#六个性能用例)。

## 历史草稿

在旧草稿上运行以下命令。退出码为 1，26 个参数组合都在公共计时器清理 L2 的步骤抛出了同一个异常。下文保留首条栈和 pytest 的全部失败项，省略重复的 25 条栈和告警。没有可用的标准时延或可刷新的标准性能基线。仓库计时器未修改。

```bash
python -m pytest tests/quant/test_quant_fp4_pack.py -m benchmark --run-benchmark -v --tb=short
```

```text
________ test_quant_fp4_benchmark[direction=pack,rows=8192,width=8192,] ________
tests/quant/test_quant_fp4_pack.py:348: in test_quant_fp4_benchmark
    time_us = benchmark_timer(lambda: op(x, out=out))
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
tests/pytest_benchmark_plugin.py:759: in _timer
    return do_bench(fn, **kwargs) * 1e3  # ms → us
           ^^^^^^^^^^^^^^^^^^^^^^
/opt/venv/lib/python3.12/site-packages/tilelang/profiler/bench.py:144: in do_bench
    return _do_bench_impl(
/opt/venv/lib/python3.12/site-packages/tilelang/profiler/bench.py:212: in _do_bench_impl
    _flush_cache(cache)
/opt/venv/lib/python3.12/site-packages/tilelang/profiler/torch_bench.py:33: in _flush_cache
    raise RuntimeError(f"aclrtDeviceL2CacheFlush failed: {status}")
E   RuntimeError: aclrtDeviceL2CacheFlush failed: 207000

FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=8192,width=8192,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=4096,width=4096,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=2048,width=16384,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=4096,width=1024,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=1024,width=32768,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=65536,width=128,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=65536,width=256,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=32,width=4096,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=1024,width=8194,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=1,width=16777216,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=256,width=1024,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=8192,width=512,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=pack,rows=2048,width=2048,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=8192,width=8192,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=4096,width=4096,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=2048,width=16384,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=4096,width=1024,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=1024,width=32768,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=65536,width=128,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=65536,width=256,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=32,width=4096,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=1024,width=8194,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=1,width=16777216,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=256,width=1024,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=8192,width=512,]
FAILED tests/quant/test_quant_fp4_pack.py::test_quant_fp4_benchmark[direction=unpack,rows=2048,width=2048,]
=============== 26 failed, 51 deselected, 14 warnings in 29.22s ================
```
