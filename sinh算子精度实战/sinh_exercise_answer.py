"""Sinh 算子填空练习——标准答案（讲师用，勿下发给学员）。

与 sinh_exercise.py 结构完全一致，只把四个 TODO 填好：

  * TODO 1~3：显式 SIMD，对应 sinh_simd.py；
  * TODO 4  ：SIMT，对应 sinh_simt.py。

用法：

    python sinh_exercise_answer.py --mode simd
    python sinh_exercise_answer.py --mode simt

    # 调试：打印 0 号 block 即将写回 GM 的 x_ub（输出很大，仅调试用）
    python sinh_exercise_answer.py --print-ub

运行成功会打印：

    PASS (rtol=1e-5, atol=1e-5): ...
"""

import argparse

import tilelang
import tilelang.ascend.language as T

LANES_FP32 = 64  # 2048-bit / 32-bit


@tilelang.jit(out_idx=[-1])
def sinh_kernel(
    M,
    N,
    block_M=128,
    block_N=256,
    mode="simd",
    dtype="float32",
    debug=False,
):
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

            # 就地计算：单缓冲 128×256×fp32 = 128 KiB
            x_ub = T.alloc_shared((block_M, block_N), dtype)

            # 1. 搬入当前 tile
            T.copy(
                X[
                    bx * block_M : (bx + 1) * block_M,
                    by * block_N : (by + 1) * block_N,
                ],
                x_ub,
            )

            # 2. 计算区
            if mode == "simd":
                # 必做：显式 SIMD，每轮处理 64 个 fp32
                with T.SimdVF():
                    m32 = T.simd.pset(32)

                    for r in T.serial(block_M):
                        for c in T.serial(chunks):
                            v = T.simd.vld(x_ub[r, c * LANES_FP32])

                            # TODO 1: ep = e^x
                            ep = T.simd.vexp(v, m32)

                            # TODO 2: en = e^(-x)
                            en = T.simd.vexp(T.simd.vneg(v, m32), m32)

                            # TODO 3: out = (ep - en) * 0.5
                            out = T.simd.vmuls(
                                T.simd.vsub(ep, en, m32), 0.5, m32
                            )

                            T.simd.vsts(
                                x_ub[r, c * LANES_FP32], out, m32
                            )
            else:
                # 选做：SIMT，由编译器把迭代分给线程
                with T.SimtVF(threads=1024):
                    for i, j in T.Parallel(block_M, block_N):
                        xf = T.Cast("float32", x_ub[i, j])

                        # TODO 4: 用标量公式写回
                        #         sinh(x) = (exp(x) - exp(-x)) * 0.5
                        x_ub[i, j] = (T.exp(xf) - T.exp(-xf)) * 0.5

            # 调试：打印即将写回 GM 的 x_ub（就地计算后的结果）。
            # 只在 0 号 block 打印，否则每个 block 都会输出一遍；
            # 整块 128×256 = 32768 个元素，输出很大，调完记得关掉。
            if debug:
                if cid == 0:
                    T.print(x_ub, msg="x_ub before UB->GM")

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

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["simd", "simt"], default="simd")
    parser.add_argument(
        "--print-ub",
        action="store_true",
        help="打印 0 号 block 即将写回 GM 的 x_ub（输出很大，仅调试用）",
    )
    parser.add_argument("--no-source", action="store_true")
    args = parser.parse_args()

    M, N = 1024, 1024
    block_M, block_N = 128, 256

    kernel = sinh_kernel(
        M,
        N,
        block_M,
        block_N,
        mode=args.mode,
        dtype="float32",
        debug=args.print_ub,
    )

    # 打印生成的 CCE：SIMD 版应看到 __simd_vf__ + simd_inst::*，
    # SIMT 版应看到 __simt_vf__ + threadIdx.x + expf。
    if not args.no_source:
        print("=" * 20, f"CCE source ({args.mode.upper()})", "=" * 20)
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
        f"PASS (rtol=1e-5, atol=1e-5): mode={args.mode} "
        f"shape={tuple(y.shape)} max_abs={max_abs:.3e}"
    )
