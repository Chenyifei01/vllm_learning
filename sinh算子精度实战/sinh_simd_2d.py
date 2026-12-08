"""Sinh 基础篇：TileLang Ascend SIMD 编程（2D 输入、bf16）。

任务：给定 X，形状 (M, N)、dtype bf16，求 Y = sinh(X)，形状/dtype 不变。

    sinh(x) = (e^x - e^-x) / 2

本文件是基础篇的参考实现，只使用最基础的三样东西：
  1. 2D 形状：一行一个 AI Core，行内按 2048-bit 向量寄存器分块；
  2. SIMD 显式指令：T.SimdVF + T.simd.vld/vcvt/vexp/vsub/vmuls/vsts；
  3. bf16 存储、fp32 计算。

为什么 bf16 不在 bf16 里直接算：
  * CANN 的向量指令没有 bf16 的 exp / neg 重载，bf16 必须升 fp32 才能算；
  * bf16 只有 7 位显式尾数，近零处 e^x - e^-x 的抵消会吃掉有效位。

和 tanh 不同，sinh 没有“稳定式”可选：sinh 本身的取值范围就超过 fp32，
|x| ≳ 89.4 时正确结果就是 inf。公式的问题只是把上溢点提前到了 88.72
（e^x 先溢出），两者之间是一条窄窄的错误窗口，详见教程第四节。
"""

import functools

import torch
import tilelang
import tilelang.ascend.language as T

DTYPE = "bfloat16"
VEC_BITS = 2048                      # Ascend 向量寄存器宽度
LANES_BF16 = VEC_BITS // 16          # 128
LANES_FP32 = VEC_BITS // 32          # 64


def sinh_simd_kernel(rows, cols):
    """构造 2D sinh kernel：grid = rows，每行一条 core。

    cols 必须是 LANES_BF16 的整数倍；主机侧包装函数负责补零。
    """
    if cols <= 0 or cols % LANES_BF16 != 0:
        raise ValueError(f"cols={cols} must be a positive multiple of {LANES_BF16}")
    chunks = cols // LANES_BF16

    @T.prim_func
    def main(
        X: T.Tensor((rows, cols), DTYPE),
        Y: T.Tensor((rows, cols), DTYPE),
    ):
        with T.Kernel(rows) as bx:
            x = T.alloc_shared((cols,), DTYPE)
            y = T.alloc_shared((cols,), DTYPE)

            # 一整行搬进 UB。2D 切片 X[bx, 0:cols] 就是第 bx 行。
            T.copy(X[bx, 0:cols], x)

            with T.SimdVF():
                m16 = T.simd.pset(16)   # 128 个 bf16 lane
                m32 = T.simd.pset(32)   # 64 个 fp32 lane

                for c in T.serial(chunks):
                    # 一个 bf16 寄存器装 128 个数；升 fp32 后变成两个 64-lane 寄存器。
                    v = T.simd.vld(x[c * LANES_BF16])
                    lo = T.simd.vcvt(v, "float32", m16, part=0)
                    hi = T.simd.vcvt(v, "float32", m16, part=1)

                    # sinh = (e^x - e^-x) * 0.5，前 64 个
                    ep_lo = T.simd.vexp(lo, m32)
                    en_lo = T.simd.vexp(T.simd.vneg(lo, m32), m32)
                    out_lo = T.simd.vmuls(T.simd.vsub(ep_lo, en_lo, m32), 0.5, m32)

                    # 后 64 个
                    ep_hi = T.simd.vexp(hi, m32)
                    en_hi = T.simd.vexp(T.simd.vneg(hi, m32), m32)
                    out_hi = T.simd.vmuls(T.simd.vsub(ep_hi, en_hi, m32), 0.5, m32)

                    # 两个 64-lane 结果窄化成两个 bf16 半寄存器，再按 part 拼回 128 lane。
                    y_lo = T.simd.vcvt(out_lo, DTYPE, m32, part=0)
                    y_hi = T.simd.vcvt(out_hi, DTYPE, m32, part=1)
                    T.simd.vsts(y[c * LANES_BF16], T.simd.vadd(y_lo, y_hi, m16), m16)

            T.copy(y, Y[bx, 0:cols])

    return main


@functools.lru_cache(maxsize=None)
def _compiled(rows, padded_cols):
    return tilelang.compile(sinh_simd_kernel(rows, padded_cols), out_idx=-1)


def sinh_simd(x):
    """基础篇入口：只接受 2D bf16 NPU 张量，列方向自动补零到 128 的整数倍。"""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"expect a torch.Tensor, got {type(x).__name__}")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"基础篇只支持 bfloat16，got {x.dtype}")
    if x.dim() != 2:
        raise ValueError(f"基础篇只支持 2D 输入，got shape {tuple(x.shape)}")
    if x.device.type != "npu":
        raise ValueError(f"this kernel targets Ascend NPU, got device {x.device}")

    rows, cols = x.shape
    padded_cols = (cols + LANES_BF16 - 1) // LANES_BF16 * LANES_BF16
    if padded_cols != cols:
        # sinh(0) = 0，补零不会污染有效输出。
        padded = torch.zeros(rows, padded_cols, dtype=x.dtype, device=x.device)
        padded[:, :cols] = x
    else:
        padded = x

    out = _compiled(rows, padded_cols)(padded)
    return out[:, :cols].contiguous()


if __name__ == "__main__":
    import torch_npu  # noqa: F401  (注册 npu 设备)

    # 原始算子的测试形态：[8, 2048]、U(-3, 3)、bf16。
    torch.manual_seed(0)
    x = (torch.rand(8, 2048, device="npu") * 6.0 - 3.0).to(torch.bfloat16)
    # 真值先在 fp64 里算，再正确舍入到 bf16；直接和 fp64 比会把 bf16 的量化误差
    # 误当成实现误差。
    golden = torch.sinh(x.cpu().double()).to(torch.bfloat16)

    y = sinh_simd(x).cpu()
    exact = (y.view(torch.int16) == golden.view(torch.int16)).float().mean().item()
    print(
        f"simd/bf16 bit-exact={exact:.4f}  "
        f"inf={torch.isinf(y.float()).sum().item()}  nan={torch.isnan(y.float()).sum().item()}"
    )
