"""Tanh 基础篇：TileLang Ascend SIMD 编程（2D 输入、bf16）。

任务：给定 X，形状 (M, N)、dtype bf16，求 Y = tanh(X)，形状/dtype 不变。

本文件是基础篇的参考实现，只使用最基础的三样东西：
  1. 2D 形状：一行一个 AI Core，行内按 2048-bit 向量寄存器分块；
  2. SIMD 显式指令：T.SimdVF + T.simd.vld/vcvt/vexp/vdiv/vsts；
  3. bf16 存储、fp32 计算。

为什么 bf16 不在 bf16 里直接算：
  * CANN 的向量指令没有 bf16 的 exp / div 重载，bf16 必须升 fp32 才能算；
  * bf16 只有 8 位尾数，近零处 e^x - e^-x 的抵消会把有效位吃光
    （详见教程第四节与实测表）。

两条公式：
  exp    (e^x - e^-x) / (e^x + e^-x)          |x| > 88.72 时 fp32 的 exp 上溢
  stable sign(x) * (1 - e^-2|x|) / (1 + e^-2|x|)   指数落在 (0, 1]，不存在上溢
基础实现先照抄 exp 公式（与原始 AscendC 算子一致），stable 留给练习。
"""

import functools

import torch
import tilelang
import tilelang.ascend.language as T

DTYPE = "bfloat16"
VEC_BITS = 2048                      # Ascend 向量寄存器宽度
LANES_BF16 = VEC_BITS // 16          # 128
LANES_FP32 = VEC_BITS // 32          # 64
FORMULAS = ("exp", "stable")


def tanh_simd_kernel(rows, cols, formula="exp"):
    """构造 2D tanh kernel：grid = rows，每行一条 core。

    cols 必须是 LANES_BF16 的整数倍；主机侧包装函数负责补零。
    """
    if formula not in FORMULAS:
        raise ValueError(f"formula must be one of {FORMULAS}, got {formula!r}")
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

                    if formula == "exp":
                        # 前半 64 个
                        ep_lo = T.simd.vexp(lo, m32)
                        en_lo = T.simd.vexp(T.simd.vneg(lo, m32), m32)
                        out_lo = T.simd.vdiv(
                            T.simd.vsub(ep_lo, en_lo, m32),
                            T.simd.vadd(ep_lo, en_lo, m32),
                            m32,
                        )
                        # 后半 64 个
                        ep_hi = T.simd.vexp(hi, m32)
                        en_hi = T.simd.vexp(T.simd.vneg(hi, m32), m32)
                        out_hi = T.simd.vdiv(
                            T.simd.vsub(ep_hi, en_hi, m32),
                            T.simd.vadd(ep_hi, en_hi, m32),
                            m32,
                        )
                    else:
                        # stable: e^(-2|x|) <= 1，再补符号
                        e_lo = T.simd.vexp(T.simd.vmuls(T.simd.vabs(lo, m32), -2.0, m32), m32)
                        e_hi = T.simd.vexp(T.simd.vmuls(T.simd.vabs(hi, m32), -2.0, m32), m32)
                        # 1 - e = -(e - 1)
                        num_lo = T.simd.vneg(T.simd.vadds(e_lo, -1.0, m32), m32)
                        num_hi = T.simd.vneg(T.simd.vadds(e_hi, -1.0, m32), m32)
                        den_lo = T.simd.vadds(e_lo, 1.0, m32)
                        den_hi = T.simd.vadds(e_hi, 1.0, m32)
                        r_lo = T.simd.vdiv(num_lo, den_lo, m32)
                        r_hi = T.simd.vdiv(num_hi, den_hi, m32)
                        neg_lo = T.simd.vcmps(lo, 0.0, m32, op="lt")
                        neg_hi = T.simd.vcmps(hi, 0.0, m32, op="lt")
                        out_lo = T.simd.vsel(T.simd.vneg(r_lo, m32), r_lo, neg_lo)
                        out_hi = T.simd.vsel(T.simd.vneg(r_hi, m32), r_hi, neg_hi)

                    # 两个 64-lane 结果窄化成两个 bf16 半寄存器，再按 part 拼回 128 lane。
                    y_lo = T.simd.vcvt(out_lo, DTYPE, m32, part=0)
                    y_hi = T.simd.vcvt(out_hi, DTYPE, m32, part=1)
                    T.simd.vsts(y[c * LANES_BF16], T.simd.vadd(y_lo, y_hi, m16), m16)

            T.copy(y, Y[bx, 0:cols])

    return main


@functools.lru_cache(maxsize=None)
def _compiled(rows, padded_cols, formula):
    return tilelang.compile(
        tanh_simd_kernel(rows, padded_cols, formula=formula), out_idx=-1
    )


def tanh_simd(x, formula="exp"):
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
        # tanh(0) = 0，补零不会污染有效输出。
        padded = torch.zeros(rows, padded_cols, dtype=x.dtype, device=x.device)
        padded[:, :cols] = x
    else:
        padded = x

    out = _compiled(rows, padded_cols, formula)(padded)
    return out[:, :cols].contiguous()


if __name__ == "__main__":
    import torch_npu  # noqa: F401  (注册 npu 设备)

    # 原始 AscendC 工程的测试形态：[8, 2048]、U(-3, 3)。
    torch.manual_seed(0)
    x = (torch.rand(8, 2048, device="npu") * 6.0 - 3.0).to(torch.bfloat16)
    # 真值先在 fp64 里算，再正确舍入到 bf16；直接和 fp64 比会把 bf16 的量化误差
    # （|y|≈1 处约 2e-3）误当成实现误差。
    golden = torch.tanh(x.cpu().double()).to(torch.bfloat16)

    for formula in FORMULAS:
        y = tanh_simd(x, formula=formula).cpu()
        exact = (y.view(torch.int16) == golden.view(torch.int16)).float().mean().item()
        print(
            f"{formula:7s} bit-exact={exact:.4f}  "
            f"nan={torch.isnan(y.float()).sum().item()}"
        )
