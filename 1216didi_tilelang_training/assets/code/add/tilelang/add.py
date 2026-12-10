"""Minimal TileLang Ascend 950 vector add.

N must be a multiple of tile * cores. This mirrors the kernel used in
`tilelang/examples/ascend/example_vecadd.py`.
"""

import tilelang
import tilelang.ascend.language as T


@tilelang.jit(out_idx=[-1])
def add_kernel(N, tile=8192, cores=64, stages=2):
    @T.prim_func
    def main(
        A: T.Tensor((N,), "float32"),
        B: T.Tensor((N,), "float32"),
        C: T.Tensor((N,), "float32"),
    ):
        with T.Kernel(cores) as core:
            a = T.alloc_shared((tile,), "float32")   # UB
            b = T.alloc_shared((tile,), "float32")
            c = T.alloc_shared((tile,), "float32")
            T.annotate_buffer_versions({a: stages, b: stages, c: stages})

            for step in T.Pipelined(N // (tile * cores), num_stages=stages):
                base = (step * cores + core) * tile
                T.copy(A[base:base + tile], a)       # GM -> UB
                T.copy(B[base:base + tile], b)
                with T.SimtVF(threads=2048):
                    for i in T.Parallel(tile):
                        c[i] = a[i] + b[i]
                T.copy(c, C[base:base + tile])       # UB -> GM

    return main
