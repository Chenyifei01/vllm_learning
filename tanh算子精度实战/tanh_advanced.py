"""Tanh 进阶篇：fp32 与 SIMT 编程（TileLang / Ascend）。

基础篇（`tanh_simd_2d.py`）固定了 2D、bf16、SIMD 三件事。本文件沿两个方向各走一步：

  进阶一  fp32：数据宽度变化后，向量寄存器从 128 个 bf16 lane 变成 64 个 fp32 lane，
                不再需要 part=0/1 的升宽/窄化，kernel 反而更短；
                但输出精度提高后，偏差会从“看不见”变成“数得出来”。
  进阶二  SIMT：不再手写 SIMD 指令，而是 `T.SimtVF(threads)` + `T.Parallel`，
                由编译器把线程映射成向量 lane；可以用上硬件 tanh（T.tanh）。

两个进阶方向可以自由组合：fp32 + SIMD、fp32 + SIMT、bf16 + SIMT。
"""

import functools

import torch
import tilelang
import tilelang.ascend.language as T

VEC_BITS = 2048
LANES_BF16 = VEC_BITS // 16   # 128
LANES_FP32 = VEC_BITS // 32   # 64
FORMULAS = ("exp", "stable")
ALGOS = ("exp", "tanh")


# ---------------------------------------------------------------------------
# 进阶一：fp32 + SIMD
# ---------------------------------------------------------------------------
def tanh_simd_fp32_kernel(rows, cols, formula="stable"):
    """fp32 输入输出。一个向量寄存器正好 64 个数，不需要升宽/窄化。"""
    if formula not in FORMULAS:
        raise ValueError(f"formula must be one of {FORMULAS}, got {formula!r}")
    if cols <= 0 or cols % LANES_FP32 != 0:
        raise ValueError(f"cols={cols} must be a positive multiple of {LANES_FP32}")
    chunks = cols // LANES_FP32

    @T.prim_func
    def main(
        X: T.Tensor((rows, cols), "float32"),
        Y: T.Tensor((rows, cols), "float32"),
    ):
        with T.Kernel(rows) as bx:
            x = T.alloc_shared((cols,), "float32")
            y = T.alloc_shared((cols,), "float32")

            T.copy(X[bx, 0:cols], x)

            with T.SimdVF():
                m32 = T.simd.pset(32)

                for c in T.serial(chunks):
                    v = T.simd.vld(x[c * LANES_FP32])

                    if formula == "exp":
                        ep = T.simd.vexp(v, m32)
                        en = T.simd.vexp(T.simd.vneg(v, m32), m32)
                        out = T.simd.vdiv(
                            T.simd.vsub(ep, en, m32),
                            T.simd.vadd(ep, en, m32),
                            m32,
                        )
                    else:
                        e = T.simd.vexp(T.simd.vmuls(T.simd.vabs(v, m32), -2.0, m32), m32)
                        num = T.simd.vneg(T.simd.vadds(e, -1.0, m32), m32)
                        den = T.simd.vadds(e, 1.0, m32)
                        r = T.simd.vdiv(num, den, m32)
                        neg = T.simd.vcmps(v, 0.0, m32, op="lt")
                        out = T.simd.vsel(T.simd.vneg(r, m32), r, neg)

                    T.simd.vsts(y[c * LANES_FP32], out, m32)

            T.copy(y, Y[bx, 0:cols])

    return main


# ---------------------------------------------------------------------------
# 进阶二：SIMT（线程模型交给编译器）
# ---------------------------------------------------------------------------
def tanh_simt_kernel(rows, cols, dtype="bfloat16", algo="tanh", threads=512):
    """SIMT 版：T.SimtVF 开一组线程，T.Parallel 把每行元素分给这些线程。

    algo="exp"  照抄 (e^x - e^-x)/(e^x + e^-x)，fp32 计算；
    algo="tanh" 直接用硬件 tanh 指令 T.tanh。
    """
    if dtype not in ("bfloat16", "float32"):
        raise ValueError(f"dtype must be bfloat16 or float32, got {dtype!r}")
    if algo not in ALGOS:
        raise ValueError(f"algo must be one of {ALGOS}, got {algo!r}")

    @T.prim_func
    def main(
        X: T.Tensor((rows, cols), dtype),
        Y: T.Tensor((rows, cols), dtype),
    ):
        with T.Kernel(rows) as bx:
            x = T.alloc_shared((cols,), dtype)
            y = T.alloc_shared((cols,), dtype)

            T.copy(X[bx, 0:cols], x)

            with T.SimtVF(threads=threads):
                for i in T.Parallel(cols):
                    xf = T.Cast("float32", x[i])
                    if algo == "tanh":
                        y[i] = T.Cast(dtype, T.tanh(xf))
                    else:
                        y[i] = T.Cast(
                            dtype,
                            (T.exp(xf) - T.exp(-xf)) / (T.exp(xf) + T.exp(-xf)),
                        )

            T.copy(y, Y[bx, 0:cols])

    return main


# ---------------------------------------------------------------------------
# 主机侧包装
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _compiled_simd_fp32(rows, padded_cols, formula):
    return tilelang.compile(
        tanh_simd_fp32_kernel(rows, padded_cols, formula=formula), out_idx=-1
    )


@functools.lru_cache(maxsize=None)
def _compiled_simt(rows, cols, dtype, algo, threads):
    return tilelang.compile(
        tanh_simt_kernel(rows, cols, dtype=dtype, algo=algo, threads=threads),
        out_idx=-1,
    )


def _check_2d_npu(x, dtype):
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"expect a torch.Tensor, got {type(x).__name__}")
    if x.dtype != dtype:
        raise TypeError(f"expect {dtype}, got {x.dtype}")
    if x.dim() != 2:
        raise ValueError(f"只支持 2D 输入，got shape {tuple(x.shape)}")
    if x.device.type != "npu":
        raise ValueError(f"this kernel targets Ascend NPU, got device {x.device}")


def tanh_simd_fp32(x, formula="stable"):
    """fp32 + SIMD 入口；列方向补零到 64 的整数倍。"""
    _check_2d_npu(x, torch.float32)

    rows, cols = x.shape
    padded_cols = (cols + LANES_FP32 - 1) // LANES_FP32 * LANES_FP32
    if padded_cols != cols:
        padded = torch.zeros(rows, padded_cols, dtype=x.dtype, device=x.device)
        padded[:, :cols] = x
    else:
        padded = x

    out = _compiled_simd_fp32(rows, padded_cols, formula)(padded)
    return out[:, :cols].contiguous()


def tanh_simt(x, dtype="bfloat16", algo="tanh", threads=512):
    """SIMT 入口；T.Parallel 能处理任意列数，不需要 padding。"""
    _check_2d_npu(x, torch.float32 if dtype == "float32" else torch.bfloat16)

    rows, cols = x.shape
    return _compiled_simt(rows, cols, dtype, algo, threads)(x)


if __name__ == "__main__":
    import torch_npu  # noqa: F401  (注册 npu 设备)

    torch.manual_seed(0)
    xf = torch.rand(8, 2048, device="npu") * 6.0 - 3.0

    variants = [
        ("fp32/simd/stable", torch.float32, lambda t: tanh_simd_fp32(t, "stable")),
        ("fp32/simd/exp", torch.float32, lambda t: tanh_simd_fp32(t, "exp")),
        ("bf16/simt/tanh", torch.bfloat16, lambda t: tanh_simt(t, "bfloat16", "tanh")),
        ("bf16/simt/exp", torch.bfloat16, lambda t: tanh_simt(t, "bfloat16", "exp")),
        ("fp32/simt/tanh", torch.float32, lambda t: tanh_simt(t, "float32", "tanh")),
    ]

    for name, dtype, fn in variants:
        xin = xf.to(dtype)
        y = fn(xin).cpu()
        # 真值：fp64 tanh 后正确舍入到输出 dtype。
        ref = torch.tanh(xin.cpu().double()).to(dtype)
        if dtype == torch.bfloat16:
            exact = (y.view(torch.int16) == ref.view(torch.int16)).float().mean().item()
        else:
            exact = (y.view(torch.int32) == ref.view(torch.int32)).float().mean().item()
        print(f"{name:18s} bit-exact={exact:.4f}")
