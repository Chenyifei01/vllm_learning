"""Controlled num_stages sweep for a pipelined SIMD vector-add on Ascend."""

import torch
import tilelang
import tilelang.ascend.language as T
from tilelang.profiler import do_bench

# Work around aclrtDeviceL2CacheFlush returning 207000 on this host.
import tilelang.profiler.bench as bench_mod
import tilelang.profiler.msprof as msprof_mod
import tilelang.profiler.torch_bench as torch_bench_mod

_noop = lambda cache: None
torch_bench_mod._flush_cache = _noop
msprof_mod._flush_cache = _noop
bench_mod._flush_cache = _noop


def vector_add(N, tile, num_stages, num_blocks=64, num_threads=2048):
    iterations = N // (tile * num_blocks)
    assert N % (tile * num_blocks) == 0

    @T.prim_func
    def main(A: T.Tensor((N,), "float32"), B: T.Tensor((N,), "float32"), C: T.Tensor((N,), "float32")):
        with T.Kernel(num_blocks) as bx:
            a = T.alloc_shared((tile,), "float32")
            b = T.alloc_shared((tile,), "float32")
            c = T.alloc_shared((tile,), "float32")
            T.annotate_buffer_versions({a: num_stages, b: num_stages, c: num_stages})
            for step in T.Pipelined(iterations, num_stages=num_stages):
                begin = (step * num_blocks + bx) * tile
                T.copy(A[begin : begin + tile], a)
                T.copy(B[begin : begin + tile], b)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for i in range(tile // 64):
                        a_reg = T.simd.vld(a[i * 64])
                        b_reg = T.simd.vld(b[i * 64])
                        result = T.simd.vadd(a_reg, b_reg, mask)
                        T.simd.vsts(c[i * 64], result, mask)
                T.copy(c, C[begin : begin + tile])

    return main


def bench(tile, num_stages, N=2**30):
    ub_bytes = 3 * tile * 4 * num_stages
    if ub_bytes > 216 * 1024:
        print(f"tile={tile} stages={num_stages}: skipped, UB plan {ub_bytes / 1024:.0f} KiB > 216 KiB", flush=True)
        return
    kernel = tilelang.compile(vector_add(N, tile, num_stages), out_idx=-1)
    a, b = torch.randn(N, device="npu"), torch.randn(N, device="npu")
    latency = do_bench(lambda: kernel(a, b), backend="msprof", _n_warmup=30, _n_repeat=10)
    bandwidth = 3 * N * 4 / (latency * 1e6)
    print(
        f"tile={tile} stages={num_stages} ub={ub_bytes / 1024:.0f}KiB: "
        f"{latency * 1000:.2f} us | {bandwidth:.2f} GB/s",
        flush=True,
    )


print("### stages sweep, tile=4096", flush=True)
for stages in (1, 2, 3, 4):
    bench(4096, stages)

print("### stages sweep, tile=8192", flush=True)
for stages in (1, 2):
    bench(8192, stages)

print("### tile sweep, stages=2", flush=True)
for tile in (2048, 4096, 8192):
    bench(tile, 2)
