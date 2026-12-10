"""Sinh 显式 SIMD 优化版（一）：只做多缓冲，grid 仍是 m_num × n_num 个 block。

用 T.Pipelined + 多版本 UB 做搬运/计算流水；不固定核数，对照
sinh_simd_persistent.py（固定核数 + 多缓冲）。

与 sinh_simd.py 的区别只在切分：

  * 原来每个 core 一次处理 128×256 的整块，DMA 和计算基本串行；
  * 这里每个 core 把 128 行切成 2 个 64×256 的子块，
    用 T.Pipelined(steps, num_stages=N) 让第 i 块的 UB->GM 搬出、
    第 i+1 块的 GM->UB 搬入与当前块的计算重叠；
  * T.annotate_buffer_versions({x_ub: num_stages}) 给 UB 开 num_stages 份，
    避免流水相邻阶段读写同一块内存。

精度与 sinh_simd.py 完全一致（同一公式、同一 lane 划分）。
"""

import tilelang
import tilelang.ascend.language as T

LANES_FP32 = 64  # 2048-bit / 32-bit


@tilelang.jit(out_idx=[-1])
def sinh_kernel(
    M,
    N,
    block_M=128,
    block_N=256,
    sub_M=64,
    num_stages=2,
    dtype="float32",
    print_ub=False,
):
    m_num = M // block_M
    n_num = N // block_N
    steps = block_M // sub_M
    chunks = block_N // LANES_FP32
    if M % block_M or N % block_N or block_M % sub_M:
        raise ValueError(
            f"expect M%{block_M}==0, N%{block_N}==0, block_M%{sub_M}==0, got {M}x{N}"
        )

    @T.prim_func
    def main(
        X: T.Tensor((M, N), dtype),
        Y: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(m_num * n_num) as cid:
            bx = cid // n_num
            by = cid % n_num

            # 子块 64×256×fp32 = 64 KiB，num_stages 份一共 128 KiB
            x_ub = T.alloc_shared((sub_M, block_N), dtype)
            T.annotate_buffer_versions({x_ub: num_stages})

            for s in T.Pipelined(steps, num_stages=num_stages):
                row0 = bx * block_M + s * sub_M
                col0 = by * block_N

                # 1. 搬入第 s 个子块
                T.copy(
                    X[row0 : row0 + sub_M, col0 : col0 + block_N],
                    x_ub,
                )

                # 2. 显式 SIMD：每轮 64 个 fp32
                with T.SimdVF():
                    m32 = T.simd.pset(32)

                    for r in T.serial(sub_M):
                        for c in T.serial(chunks):
                            v = T.simd.vld(x_ub[r, c * LANES_FP32])
                            ep = T.simd.vexp(v, m32)
                            en = T.simd.vexp(T.simd.vneg(v, m32), m32)
                            out = T.simd.vmuls(
                                T.simd.vsub(ep, en, m32), 0.5, m32
                            )
                            T.simd.vsts(x_ub[r, c * LANES_FP32], out, m32)

                # 3. 搬出第 s 个子块（--print-ub 时才打印，避免污染性能采集）
                if print_ub:
                    if cid == 0:
                        T.print(x_ub, msg="x_ub before UB->GM")
                T.copy(
                    x_ub,
                    Y[row0 : row0 + sub_M, col0 : col0 + block_N],
                )

    return main


if __name__ == "__main__":
    import argparse

    import torch
    import torch_npu  # noqa: F401  (注册 npu 设备)

    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--sub-m", type=int, default=64)
    parser.add_argument("--num-stages", type=int, default=2)
    parser.add_argument("--print-ub", action="store_true")
    parser.add_argument("--no-source", action="store_true")
    args = parser.parse_args()

    M, N = args.m, args.n
    block_M, block_N = 128, 256

    kernel = sinh_kernel(
        M,
        N,
        block_M,
        block_N,
        sub_M=args.sub_m,
        num_stages=args.num_stages,
        dtype="float32",
        print_ub=args.print_ub,
    )

    if not args.no_source:
        print("=" * 20, "CCE source (pipelined SIMD)", "=" * 20)
        print(kernel.get_kernel_source())

    x = torch.randn(M, N, dtype=torch.float32, device="npu")
    y = kernel(x)
    ref = torch.sinh(x)

    max_abs = (y - ref).abs().max().item()
    try:
        torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)
    except AssertionError:
        print(f"FAIL: max_abs={max_abs:.3e}")
        raise
    print(
        f"PASS (rtol=1e-5, atol=1e-5): shape={tuple(y.shape)} "
        f"sub_M={args.sub_m} stages={args.num_stages} max_abs={max_abs:.3e}"
    )
