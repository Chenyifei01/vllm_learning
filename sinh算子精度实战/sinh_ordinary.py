"""Sinh 普通写法：用 T.tile.* 整块算子描述计算，不出现线程 / lane / mask。

kernel 主体保持旧版 TileLang-Ascend 的写法：

    T.tile.exp(exp_x_ub, x_ub)
    T.tile.mul(neg_x_ub, x_ub, -1.0)
    T.tile.exp(exp_neg_x_ub, neg_x_ub)
    T.tile.sub(y_ub, exp_x_ub, exp_neg_x_ub)
    T.tile.mul(y_ub, y_ub, 0.5)

说明：本仓（tilelang 0.1.16+git37d66396）的 Ascend 方言**没有**内置 T.tile，
也没有 alloc_ub / is_npu / (cid, vid)。这里用 3 个 @T.macro 补一个只包含
exp / mul / sub 的 tile 命名空间，语法与旧版一致。

为什么这三个宏内部还是 T.SimtVF + T.Parallel：
1. Ascend 后端要求逐元素循环位于 VF 块内，否则语义检查直接报
   "T.Parallel loop must be inside a VF block"；
2. CANN 9.3 的 expf 只能从 simt_vf 函数调用，纯标量循环无法编译。
对调用方而言，这一层是不可见的——代码里只有整块算子。

UB 容量：5 个 64×128×fp32 的 tile 共 160 KiB，在单核 UB 上限内。
"""

from types import SimpleNamespace

import tilelang
import tilelang.ascend.language as T


# ---------------------------------------------------------------------------
# tile 级算子：输入输出都是 UB 上同形状的二维块
# ---------------------------------------------------------------------------
@T.macro
def tile_exp(dst, src):
    """dst[i, j] = exp(src[i, j])"""
    rows, cols = src.shape
    with T.SimtVF(threads=1024):
        for i, j in T.Parallel(rows, cols):
            dst[i, j] = T.exp(src[i, j])


@T.macro
def tile_mul(dst, src, scalar):
    """dst[i, j] = src[i, j] * scalar"""
    rows, cols = src.shape
    with T.SimtVF(threads=1024):
        for i, j in T.Parallel(rows, cols):
            dst[i, j] = src[i, j] * scalar


@T.macro
def tile_sub(dst, lhs, rhs):
    """dst[i, j] = lhs[i, j] - rhs[i, j]"""
    rows, cols = lhs.shape
    with T.SimtVF(threads=1024):
        for i, j in T.Parallel(rows, cols):
            dst[i, j] = lhs[i, j] - rhs[i, j]


# 课程用的兼容层：让 kernel 里可以原样写 T.tile.exp(...)。
# 仅为模拟旧版 API，不是 TileLang 自带命名空间。
T.tile = SimpleNamespace(exp=tile_exp, mul=tile_mul, sub=tile_sub)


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
            T.tile.exp(exp_x_ub, x_ub)
            T.tile.mul(neg_x_ub, x_ub, -1.0)
            T.tile.exp(exp_neg_x_ub, neg_x_ub)

            # 3. sinh(x) = (exp(x) - exp(-x)) / 2
            T.tile.sub(y_ub, exp_x_ub, exp_neg_x_ub)
            T.tile.mul(y_ub, y_ub, 0.5)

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
    except AssertionError:
        print(f"FAIL: max_abs={max_abs:.3e}")
        raise
    print(f"PASS (rtol=1e-5, atol=1e-5): shape={tuple(y.shape)} max_abs={max_abs:.3e}")
