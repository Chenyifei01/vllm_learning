# -*- coding: utf-8 -*-
"""MuonUpdate / NewtonSchulz 的 golden 参考实现（fp64 CPU，PyTorch）。

约定（与设计文档一致）：

* 动量用 EMA：``M <- beta*M + (1-beta)*G``；Nesterov 方向
  ``D <- beta*M_new + (1-beta)*G``（``M_new`` 为更新后的动量）。
* 经典动量（Moonlight 写法 ``M <- beta*M + G``）可通过
  ``G' = G/(1-beta)``、``lr' = lr*(1-beta)`` 等价映射到本实现。
* Newton-Schulz 先用 Frobenius 范数归一化，再迭代
  ``X <- (a*I + b*A + c*A^2) X``，``A = X X^T``。
* 缩放：``s = 0.2*sqrt(max(m,n))``（moonlight）或 ``sqrt(max(1,m/n))``（keller）。
* 参数更新：``W <- W*(1 - lr*wd) - (lr*s)*O``。

支持 2-D ``[m,n]`` 与按矩阵批处理的 3-D ``[B,m,n]``；3-D 时每个矩阵
独立归一化、独立迭代，缩放因子按单矩阵形状计算。
"""

from __future__ import annotations

import math

import torch

DEFAULT_COEFFICIENTS = (3.4445, -4.7750, 2.0315)

# 公开系数预设（数值与 MindSpeed-MM api_coefficients.py 一致）。
KELLER_COEFFICIENTS = ((3.4445, -4.7750, 2.0315),)
YOU_COEFFICIENTS = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)
_UNDAMPED_POLAR_EXPRESS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
POLAR_EXPRESS_SAFETY_FACTOR = 1.05
POLAR_EXPRESS_COEFFICIENTS = tuple(
    (
        a / POLAR_EXPRESS_SAFETY_FACTOR,
        b / POLAR_EXPRESS_SAFETY_FACTOR ** 3,
        c / POLAR_EXPRESS_SAFETY_FACTOR ** 5,
    )
    for a, b, c in _UNDAMPED_POLAR_EXPRESS
)
NS_COEFFICIENT_PRESETS = {
    "keller": KELLER_COEFFICIENTS,
    "you": YOU_COEFFICIENTS,
    "polar_express": POLAR_EXPRESS_COEFFICIENTS,
}


def resolve_schedule(coefficients=None, steps=5):
    """把系数展开成逐步 schedule。

    ``coefficients`` 可以是预设名（``"keller"`` / ``"you"`` /
    ``"polar_express"``，golden 的便利入口），也可以是长度 3 的倍数的
    float 列表（算子属性的形式）。步数超过组数时重复最后一组，与
    MindSpeed-MM / torch 的语义一致；传长度 3 即"同一组系数用满所有步"。
    """
    if steps < 0 or steps >= 100:
        raise ValueError(f"steps must be in [0, 100), got {steps}")
    if isinstance(coefficients, str):
        try:
            triples = NS_COEFFICIENT_PRESETS[coefficients]
        except KeyError:
            raise ValueError(
                f"unknown preset {coefficients!r}, expected one of "
                f"{sorted(NS_COEFFICIENT_PRESETS)}"
            ) from None
    else:
        coeffs = tuple(
            float(v) for v in (DEFAULT_COEFFICIENTS if coefficients is None else coefficients)
        )
        if len(coeffs) == 0 or len(coeffs) % 3 != 0:
            raise ValueError(
                f"coefficients must be a non-empty multiple of 3, got {len(coeffs)}"
            )
        triples = tuple(coeffs[3 * i: 3 * i + 3] for i in range(len(coeffs) // 3))
    return [triples[min(i, len(triples) - 1)] for i in range(steps)]


def _check_matrix(x):
    if x.dim() not in (2, 3):
        raise ValueError(f"expect 2-D or 3-D tensor, got shape {tuple(x.shape)}")
    if x.shape[-2] < 1 or x.shape[-1] < 1:
        raise ValueError(f"matrix dims must be >= 1, got {tuple(x.shape)}")


def newton_schulz(x, steps=5, eps=1e-7, coefficients=None, transpose=0, dst_type=0):
    """Newton-Schulz 正交化。

    Args:
        x: ``[m,n]`` 或 ``[B,m,n]``。
        steps: 迭代步数，0 表示只归一化。
        eps: 归一化分母的加性保护，``X0 = X / (||X||_F + eps)``。
        coefficients: 长度 3 的倍数的 ``(a,b,c)`` 列表，或预设名
            （``"keller"`` / ``"you"`` / ``"polar_express"``）；步数超过
            组数时重复最后一组（Keller 系数即 ``[3.4445,-4.7750,2.0315]``）。
        transpose: 0=自动（m>n 时转置），1=不转置，2=强制转置。
        dst_type: 0=返回 x 的 dtype，1=返回 fp32。

    Returns:
        与 x 同形；数值在 fp64 中计算，按 ``dst_type`` 回写。
    """
    _check_matrix(x)
    out_dtype = x.dtype
    schedule = resolve_schedule(coefficients, steps)
    transpose = int(transpose)
    if transpose not in (0, 1, 2):
        raise ValueError(f"transpose must be 0/1/2, got {transpose}")

    y = x.to(torch.float64)
    do_t = x.shape[-2] > x.shape[-1] if transpose == 0 else bool(transpose == 2)
    if do_t:
        y = y.transpose(-2, -1)
    norm = torch.linalg.vector_norm(y, dim=(-2, -1), keepdim=True)
    y = y / (norm + eps)
    for a, b, c in schedule:
        gram = y @ y.transpose(-2, -1)
        y = a * y + (b * gram + c * (gram @ gram)) @ y
    if do_t:
        y = y.transpose(-2, -1)
    return y.to(torch.float32 if dst_type == 1 else out_dtype)


def update_scale(shape, scale_mode=1, scale_const=0.2):
    """Muon 更新的形状相关缩放因子。

    ``scale_mode``: 0=不缩放，1=``scale_const*sqrt(max(m,n))``，
    2=``sqrt(max(1,m/n))``。
    """
    m, n = int(shape[-2]), int(shape[-1])
    if scale_mode == 0:
        return 1.0
    if scale_mode == 1:
        return float(scale_const) * math.sqrt(max(m, n))
    if scale_mode == 2:
        return math.sqrt(max(1.0, m / n))
    raise ValueError(f"scale_mode must be 0/1/2, got {scale_mode}")


def muon_update(
    grad,
    var,
    accum,
    lr,
    momentum=0.95,
    nesterov=True,
    weight_decay=0.1,
    scale_mode=1,
    scale_const=0.2,
    ns_steps=5,
    ns_eps=1e-7,
    ns_coefficients=None,
    scale_shape=None,
):
    """Muon 单步参数更新。

    Args:
        grad: 梯度 G，``[m,n]`` 或 ``[B,m,n]``。
        var: 参数 W（输入值，不原地修改）。
        accum: 动量 M（输入值，不原地修改）。
        lr: 学习率（标量，float 或 0/1 元素 tensor）。
        momentum: 动量系数 beta。
        nesterov: 是否使用 Nesterov 方向。
        weight_decay: 解耦权重衰减 lambda。
        scale_mode / scale_const: 见 :func:`update_scale`。
        ns_steps / ns_eps / ns_coefficients: 透传给 :func:`newton_schulz`。
        scale_shape: 计算缩放因子用的 ``(m,n)``；默认取 ``var`` 形状。
            分片状态（ZeRO/owner）下应传全局参数形状，否则 ``s`` 会算错。

    Returns:
        ``(var_new, accum_new, update_out)``，dtype 与对应输入一致。
    """
    for name, t in (("grad", grad), ("var", var), ("accum", accum)):
        _check_matrix(t)
        if t.shape != grad.shape:
            raise ValueError(f"{name} shape {tuple(t.shape)} != grad shape {tuple(grad.shape)}")

    lr = float(lr)
    g = grad.to(torch.float64)
    w = var.to(torch.float64)
    m = accum.to(torch.float64)

    m_new = momentum * m + (1.0 - momentum) * g
    d = momentum * m_new + (1.0 - momentum) * g if nesterov else m_new
    o = newton_schulz(d, steps=ns_steps, eps=ns_eps, coefficients=ns_coefficients)
    s = update_scale(w.shape if scale_shape is None else tuple(scale_shape),
                     scale_mode, scale_const)
    w_new = w * (1.0 - lr * weight_decay) - (lr * s) * o
    return w_new.to(var.dtype), m_new.to(accum.dtype), o.to(var.dtype)


# ---------------------------------------------------------------------------
# 自检：python3 golden_muon.py
# ---------------------------------------------------------------------------
def _polar(x):
    u, _, vh = torch.linalg.svd(x.to(torch.float64), full_matrices=False)
    return u @ vh


def _rel_err(a, b):
    return (a - b).norm().item() / b.norm().item()


def _self_test():
    torch.manual_seed(0)
    passed = True

    def check(name, cond, detail=""):
        nonlocal passed
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name} {detail}")
        passed = passed and bool(cond)

    # 1. NS5 与理想极因子的误差应落在 0.1~0.35（Keller 系数的已知带）
    for shape in [(256, 256), (128, 512), (20, 30), (1, 64), (64, 1)]:
        x = torch.randn(*shape)
        err = _rel_err(newton_schulz(x), _polar(x))
        check(f"NS5 vs polar {shape}", 0.05 < err < 0.4, f"rel_err={err:.3f}")

    # 1b. 多步系数预设：随机矩阵上 You < Polar Express < Keller
    x = torch.randn(128, 256)
    ref = _polar(x)
    err_k = _rel_err(newton_schulz(x, coefficients="keller"), ref)
    err_y = _rel_err(newton_schulz(x, coefficients="you"), ref)
    err_p = _rel_err(newton_schulz(x, coefficients="polar_express"), ref)
    check("preset ordering you < polar_express < keller",
          err_y < err_p < err_k, f"you={err_y:.3f} pe={err_p:.3f} keller={err_k:.3f}")
    check("you 5-step vs polar", err_y < 5e-2, f"rel_err={err_y:.4f}")

    # 2. 与 torch.optim.Muon 的单步结果对齐（torch 内部 NS 是 bf16，容差放宽）
    p = torch.randn(64, 64, dtype=torch.float64, requires_grad=True)
    p.grad = torch.randn(64, 64, dtype=torch.float64)
    opt = torch.optim.Muon(
        [p], lr=0.02, momentum=0.95, nesterov=True, weight_decay=0.1,
        adjust_lr_fn="original", ns_steps=5,
    )
    p0, g0 = p.detach().clone(), p.grad.clone()
    opt.step()
    w_g, m_g, o_g = muon_update(
        g0, p0, torch.zeros_like(p0), 0.02, momentum=0.95, nesterov=True,
        weight_decay=0.1, scale_mode=2, ns_steps=5,
    )
    m_torch = opt.state[p]["momentum_buffer"]
    check("momentum buffer vs torch", _rel_err(m_g, m_torch) < 1e-10,
          f"rel_err={_rel_err(m_g, m_torch):.2e}")
    check("param vs torch (bf16 NS tolerance)", _rel_err(w_g, p.detach()) < 3e-2,
          f"rel_err={_rel_err(w_g, p.detach()):.2f}")

    # 3. 3-D 批处理等价于逐矩阵循环
    g3 = torch.randn(3, 32, 48)
    w3 = torch.randn(3, 32, 48)
    a3 = torch.randn(3, 32, 48)
    bw, bm, _ = muon_update(g3, w3, a3, 0.01)
    ok = True
    for i in range(3):
        lw, lm, _ = muon_update(g3[i], w3[i], a3[i], 0.01)
        ok = ok and torch.allclose(bw[i], lw, atol=1e-10) and torch.allclose(bm[i], lm, atol=1e-10)
    check("batched == per-matrix loop", ok)

    # 4. 缩放后更新 RMS 约为 0.2 量级（Moonlight 约定）
    x = torch.randn(256, 256)
    o = newton_schulz(x)
    rms = (0.2 * math.sqrt(256) * o).pow(2).mean().sqrt().item()
    check("scaled update RMS ~0.2", 0.15 < rms < 0.25, f"rms={rms:.3f}")

    # 5. 边界：零矩阵、steps=0、NaN 传播
    z = newton_schulz(torch.zeros(8, 8))
    check("zero matrix -> zero", torch.isfinite(z).all() and z.abs().max().item() < 1e-12)
    x = torch.randn(4, 6)
    y0 = newton_schulz(x, steps=0)
    check("steps=0 -> normalized input",
          torch.allclose(y0, x / x.norm(), atol=1e-10))
    xn = x.clone(); xn[0, 0] = float("nan")
    check("NaN propagates", torch.isnan(newton_schulz(xn)).any())

    # 6. schedule 语义：长度 3 复用；短于步数时重复最后一组
    check("single triple repeats",
          resolve_schedule((1.0, 2.0, 3.0), 4) == [(1.0, 2.0, 3.0)] * 4)
    check("short schedule repeats last triple",
          resolve_schedule((1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 3)
          == [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (4.0, 5.0, 6.0)])

    # 7. scale_shape 覆盖：分片状态按全局 (m,n) 算缩放
    g = torch.randn(16, 32)
    w = torch.randn(16, 32)
    mm = torch.randn(16, 32)
    w1, _, o1 = muon_update(g, w, mm, 0.01, scale_mode=1, scale_shape=(64, 32))
    s = 0.2 * math.sqrt(64.0)
    w2 = w * (1 - 0.01 * 0.1) - (0.01 * s) * o1
    check("scale_shape override", torch.allclose(w1, w2, rtol=1e-5, atol=1e-6))

    print("\nALL PASS" if passed else "\nSOME CHECKS FAILED")
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if _self_test() else 1)
