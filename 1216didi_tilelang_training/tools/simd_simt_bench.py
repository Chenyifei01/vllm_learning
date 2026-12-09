"""Run tilelang Ascend SIMD/SIMT examples with the L2-flush workaround."""

import sys

sys.path.insert(0, "/home/y00936642/tilelang/examples/ascend")

import tilelang.profiler.bench as bench_mod
import tilelang.profiler.msprof as msprof_mod
import tilelang.profiler.torch_bench as torch_bench_mod

_noop = lambda cache: None
torch_bench_mod._flush_cache = _noop
msprof_mod._flush_cache = _noop
bench_mod._flush_cache = _noop

import example_per_token_cast_to_fp8 as q
import example_vecadd as ev

print("### vecadd", flush=True)
ev.run_regression_perf(mode="simt")
ev.run_regression_perf(mode="simd")

print("### fp8 quant", flush=True)
q.run_regression_perf(mode="simt")
q.run_regression_perf(mode="simd")
