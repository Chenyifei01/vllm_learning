"""Sinh 普通写法：只写 tile 级算子，不出现线程 / lane / mask。

目标：用最接近 NumPy 的思路描述计算——

    exp_x  = exp(x)
    neg_x  = -x
    exp_nx = exp(neg_x)
    y      = (exp_x - exp_nx) * 0.5

kernel 主体只调用 tile_exp / tile_mul / tile_sub 三个“整块算子”，
不需要知道 2048-bit 向量寄存器、lane 数、mask，也不需要 T.simd.*。

实现说明：Ascend 后端要求逐元素循环必须位于 VF 块内
（否则报 "T.Parallel loop must be inside a VF block"），
且 CANN 9.3 的 expf 只能从 simt_vf 函数调用。
所以三个 tile 算子内部用 T.SimtVF + T.Parallel 实现；
对使用者而言它们就是普通的整块数学库函数。

UB 容量：5 个 64×128×fp32 的 tile 共 160 KiB，在单核 UB 上限内。
"""

import tilelang
import tilelang.ascend.language as T


# ---------------------------------------------------------------------------
# tile 级算子：输入输出都是 UB 上同形状的二维块
# ---------------------------------------------------------------------------
@T.macro
def tile_exp(dst, src, rows, cols):
    """dst[i, j] = exp(src[i, j])"""
    with T.SimtVF(threads=1024):
        for i, j in T.Parallel(rows, cols):
            dst[i, j] = T.exp(src[i, j])


@T.macro
def tile_mul(dst, src, scalar, rows, cols):
    """dst[i, j] = src[i, j] * scalar"""
    with T.SimtVF(threads=1024):
        for i, j in T.Parallel(rows, cols):
            dst[i, j] = src[i, j] * scalar


@T.macro
def tile_sub(dst, lhs, rhs, rows, cols):
    """dst[i, j] = lhs[i, j] - rhs[i, j]"""
    with T.SimtVF(threads=1024):
        for i, j in T.Parallel(rows, cols):
            dst[i, j] = lhs[i, j] - rhs[i, j]


@tilelang.jit(out_idx=[-1])
def sinh_ordinary(M, N, block_M=64, block_N=128, dtype="float32"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        X: T.Tensor((M, N), dtype),
        Y: T.Tensor((M, N), dtype),
    ):
        # 每个 core 处理一个 block_M × block_N 的 tile
        with T.Kernel(m_num * n_num) as cid:
            bx = cid // n_num
            by = cid % n_num

            x_ub = T.alloc_shared((block_M, block_N), dtype)
            neg_x_ub = T.alloc_shared((block_M, block_N), dtype)
            exp_x_ub = T.alloc_shared((block_M, block_N), dtype)
            exp_neg_x_ub = T.alloc_shared((block_M, block_N), dtype)
            y_ub = T.alloc_shared((block_M, block_N), dtype)

            # 1. 搬入当前 tile
            T.copy(
                X[
                    bx * block_M : (bx + 1) * block_M,
                    by * block_N : (by + 1) * block_N,
                ],
                x_ub,
            )

            # 2. exp(x) 与 exp(-x)
            tile_exp(exp_x_ub, x_ub, block_M, block_N)
            tile_mul(neg_x_ub, x_ub, -1.0, block_M, block_N)
            tile_exp(exp_neg_x_ub, neg_x_ub, block_M, block_N)

            # 3. sinh(x) = (exp(x) - exp(-x)) / 2
            tile_sub(y_ub, exp_x_ub, exp_neg_x_ub, block_M, block_N)
            tile_mul(y_ub, y_ub, 0.5, block_M, block_N)

            # 4. 写回
            T.copy(
                y_ub,
                Y[
                    bx * block_M : (bx + 1) * block_M,
                    by * block_N : (by + 1) * block_N,
                ],
            )

    return main


if __name__ == "__main__":
    import torch
    import torch_npu  # noqa: F401  (注册 npu 设备)

    M, N = 1024, 1024
    kernel = sinh_ordinary(M, N)

    x = torch.randn(M, N, dtype=torch.float32, device="npu")
    y = kernel(x)
    ref = torch.sinh(x)

    max_abs = (y - ref).abs().max().item()
    try:
        torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)
    except AssertionError as err:
        print(f"FAIL: max_abs={max_abs:.3e}")
        raise
    print(f"PASS (rtol=1e-5, atol=1e-5): shape={tuple(y.shape)} max_abs={max_abs:.3e}")
