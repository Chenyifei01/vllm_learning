"""Sinh 显式 SIMD 写法：单 kernel，一个 tile 一个 core。

与 sinh_simt.py 的切分完全相同（block_M × block_N 的 tile、就地计算），
区别只在计算区：

  * sinh_simt.py：T.SimtVF + T.Parallel，由编译器分配线程；
  * sinh_simd.py：T.SimdVF + T.simd.*，自己按 2048-bit 向量寄存器切 lane。

Ascend 一个 fp32 向量寄存器是 64 lane，所以每个 tile 行按 64 个元素循环：
vld → vexp → vneg → vexp → vsub → vmuls → vsts。
"""

import tilelang
import tilelang.ascend.language as T

LANES_FP32 = 64  # 2048-bit / 32-bit


@tilelang.jit(out_idx=[-1])
def sinh_kernel(M, N, block_M, block_N, dtype="float32"):
    m_num = M // block_M
    n_num = N // block_N
    chunks = block_N // LANES_FP32

    @T.prim_func
    def main(
        X: T.Tensor((M, N), dtype),
        Y: T.Tensor((M, N), dtype),
    ):
        # 每个 block 处理一个 block_M × block_N 的 tile
        with T.Kernel(m_num * n_num) as cid:
            bx = cid // n_num
            by = cid % n_num

            # 就地更新：单缓冲 128×256×fp32 = 128 KiB，在单核 UB 上限内
            x_ub = T.alloc_shared((block_M, block_N), dtype)

            # 1. 搬入当前 tile
            T.copy(
                X[
                    bx * block_M : (bx + 1) * block_M,
                    by * block_N : (by + 1) * block_N,
                ],
                x_ub,
            )

            # 2. 显式 SIMD：每轮处理 64 个 fp32
            with T.SimdVF():
                m32 = T.simd.pset(32)  # 64 个 fp32 lane

                for r in T.serial(block_M):
                    for c in T.serial(chunks):
                        v = T.simd.vld(x_ub[r, c * LANES_FP32])
                        ep = T.simd.vexp(v, m32)                          # e^x
                        en = T.simd.vexp(T.simd.vneg(v, m32), m32)        # e^-x
                        out = T.simd.vmuls(
                            T.simd.vsub(ep, en, m32), 0.5, m32
                        )                                                  # /2
                        T.simd.vsts(x_ub[r, c * LANES_FP32], out, m32)

            # 3. 写回
            T.copy(
                x_ub,
                Y[
                    bx * block_M : (bx + 1) * block_M,
                    by * block_N : (by + 1) * block_N,
                ],
            )

    return main


if __name__ == "__main__":
    import argparse

    import torch
    import torch_npu  # noqa: F401  (注册 npu 设备)

    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--no-source", action="store_true")
    args = parser.parse_args()

    M, N = args.m, args.n
    block_M, block_N = 128, 256
    if M % block_M or N % block_N:
        raise ValueError(f"M/N must be multiples of {block_M}/{block_N}, got {M}x{N}")

    kernel = sinh_kernel(M, N, block_M, block_N, dtype="float32")

    # 打印后端生成的 CCE kernel 源码（SIMD 版：显式 simd_inst::* 指令）
    if not args.no_source:
        print("=" * 60, "CCE source (SIMD)", "=" * 60)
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
    print(f"PASS (rtol=1e-5, atol=1e-5): shape={tuple(y.shape)} max_abs={max_abs:.3e}")
