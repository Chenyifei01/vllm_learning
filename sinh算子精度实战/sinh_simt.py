import tilelang
import tilelang.ascend.language as T


@tilelang.jit(out_idx=[-1])
def sinh_kernel(M, N, block_M, block_N, dtype="float32"):
    m_num = M // block_M
    n_num = N // block_N

    @T.prim_func
    def main(
        X: T.Tensor((M, N), dtype),
        Y: T.Tensor((M, N), dtype),
    ):
        # 每个 block 处理一个 block_M × block_N 的 tile。
        # Ascend 的 T.Kernel 是 1-D core 网格，只给一个索引；
        # 没有 is_npu= / vid（Vector subcore 由 SimtVF 自己映射）。
        with T.Kernel(m_num * n_num) as cid:
            bx = cid // n_num
            by = cid % n_num

            # UB 缓冲用 alloc_shared（Ascend 方言没有 alloc_ub）。
            # 逐元素计算可以就地更新，单缓冲 128×256×fp32 = 128 KiB，
            # 不会超过单核 UB 的动态共享内存上限。
            x_ub = T.alloc_shared((block_M, block_N), dtype)

            # 1. 搬入 X tile
            T.copy(
                X[
                    bx * block_M : (bx + 1) * block_M,
                    by * block_N : (by + 1) * block_N,
                ],
                x_ub,
            )

            # 2. SIMT 逐元素计算：sinh(x) = (exp(x) - exp(-x)) / 2
            #    T.Parallel 把 tile 的迭代空间分配给线程，尾段自动谓词化。
            with T.SimtVF(threads=1024):
                for i, j in T.Parallel(block_M, block_N):
                    xf = T.Cast("float32", x_ub[i, j])
                    x_ub[i, j] = T.Cast(
                        dtype,
                        (T.exp(xf) - T.exp(-xf)) * 0.5,
                    )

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
    import torch
    import torch_npu  # noqa: F401  (注册 npu 设备)

    M, N = 1024, 1024
    block_M, block_N = 128, 256

    kernel = sinh_kernel(M, N, block_M, block_N, dtype="float32")

    # 打印后端生成的 CCE kernel 源码（SIMT 版：threadIdx.x + expf）
    print("=" * 60, "CCE source (SIMT)", "=" * 60)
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
