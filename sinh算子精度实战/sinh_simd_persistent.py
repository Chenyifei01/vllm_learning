"""Sinh 显式 SIMD 优化版（二）：固定核数 + 多缓冲流水。

与 sinh_simd_pipelined.py（只做多缓冲、grid 仍随 tile 数增长）的区别是多做了
固定核数；与 sinh_simd.py 相比则是两处优化都做：

1. 固定核数。原版 `T.Kernel(m_num * n_num)` 的 block 数随 tile 数增长，
   每个 block 都是一次独立的任务下发/调度；这里固定 `T.Kernel(core_num)`，
   core_num 取设备 AIV 数（`get_aiv_num()`，950DT 为 56），每个 core 用
   `T.Persistent` 循环处理分配给自己的 tile，整个算子只下发一次。
2. 多缓冲。给 UB 开 `num_stages` 份，`T.Persistent(..., num_stages=N)` 让
   第 i 个 tile 的 UB->GM 搬出、第 i+1 个 tile 的 GM->UB 搬入与第 i 个 tile
   的计算重叠，MTE2/MTE3 与 VECTOR 并行。

tile 从 128×256 缩到 64×256 是为了给多缓冲留 UB：
`64×256×4 B × 2 份 = 128 KiB`。计算区（vld/vexp/vneg/vsub/vmuls/vsts）
与 sinh_simd.py 完全一致，精度不变。

用法：

    python sinh_simd_persistent.py                                # 64×256 tile，2 级缓冲
    python sinh_simd_persistent.py --block-m 128 --num-stages 1   # 只看优化 1
    python sinh_simd_persistent.py --block-m 32 --num-stages 2
"""

import argparse

import tilelang
import tilelang.ascend.language as T

LANES_FP32 = 64  # 2048-bit / 32-bit


def get_aiv_num(device_id: int = 0) -> int:
    """当前设备的 AIV（Vector Core）数量；Ascend 950DT 为 56。"""
    import torch_npu  # noqa: F401  (注册 npu 设备)

    return torch_npu.npu.get_device_properties(device_id).vector_core_num


@tilelang.jit(out_idx=[-1])
def sinh_kernel(
    M,
    N,
    core_num,
    block_M=64,
    block_N=256,
    num_stages=2,
    dtype="float32",
):
    m_num = M // block_M
    n_num = N // block_N
    num_tiles = m_num * n_num
    chunks = block_N // LANES_FP32

    # UB 上限 248 KiB（SIMT 上下文另占 32 KiB）；fp32 每元素 4 B
    ub_bytes = block_M * block_N * 4 * num_stages
    if ub_bytes > 248 * 1024:
        raise ValueError(
            f"UB 需求 {ub_bytes} B 超过 Ascend UB 上限 248 KiB："
            f"block_M={block_M}, block_N={block_N}, "
            f"num_stages={num_stages}"
        )

    @T.prim_func
    def main(
        X: T.Tensor((M, N), dtype),
        Y: T.Tensor((M, N), dtype),
    ):
        # 优化 1：block 数固定为 AIV 数，与 tile 总数无关
        with T.Kernel(core_num) as cid:
            # 优化 2：UB 开 num_stages 份
            x_ub = T.alloc_shared((block_M, block_N), dtype)
            T.annotate_buffer_versions({x_ub: num_stages})

            # 每个 core 按 wave 领取自己的 tile，任务只下发一次
            for tile in T.Persistent(
                [num_tiles], core_num, cid, num_stages=num_stages
            ):
                row0 = (tile // n_num) * block_M
                col0 = (tile % n_num) * block_N

                # 1. 搬入第 tile 块
                T.copy(
                    X[row0 : row0 + block_M, col0 : col0 + block_N],
                    x_ub,
                )

                # 2. 显式 SIMD：每轮 64 个 fp32
                with T.SimdVF():
                    m32 = T.simd.pset(32)

                    for r in T.serial(block_M):
                        for c in T.serial(chunks):
                            v = T.simd.vld(x_ub[r, c * LANES_FP32])
                            ep = T.simd.vexp(v, m32)
                            en = T.simd.vexp(T.simd.vneg(v, m32), m32)
                            out = T.simd.vmuls(
                                T.simd.vsub(ep, en, m32), 0.5, m32
                            )
                            T.simd.vsts(x_ub[r, c * LANES_FP32], out, m32)

                # 3. 搬出第 tile 块
                T.copy(
                    x_ub,
                    Y[row0 : row0 + block_M, col0 : col0 + block_N],
                )

    return main


if __name__ == "__main__":
    import torch
    import torch_npu  # noqa: F401  (注册 npu 设备)

    parser = argparse.ArgumentParser()
    parser.add_argument("--block-m", type=int, default=64)
    parser.add_argument("--num-stages", type=int, default=2)
    parser.add_argument(
        "--cores", type=int, default=None, help="默认取 get_aiv_num()"
    )
    parser.add_argument("--no-source", action="store_true")
    args = parser.parse_args()

    M, N = 1024, 1024
    block_N = 256
    core_num = args.cores if args.cores is not None else get_aiv_num()

    kernel = sinh_kernel(
        M,
        N,
        core_num,
        block_M=args.block_m,
        block_N=block_N,
        num_stages=args.num_stages,
        dtype="float32",
    )

    if not args.no_source:
        print("=" * 20, "CCE source (persistent SIMD)", "=" * 20)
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
        f"cores={core_num} block_M={args.block_m} stages={args.num_stages} "
        f"max_abs={max_abs:.3e}"
    )
