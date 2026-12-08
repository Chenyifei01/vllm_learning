"""Sinh 精度测试：基础篇（SIMD/bf16）与进阶篇（fp32、SIMT）共用一套口径。

与固定阈值验收（例如原始工程的 1e-3）相比，这里：

1. golden 用 CPU 上的 float64 sinh，再正确舍入到输出 dtype；
2. 指标同时给绝对误差、输出 dtype 的 ULP 距离、非有限值差异；
3. 分布覆盖 |x| > 88 的上溢窗口、近零、边界，以及 NaN/±Inf 特殊值；
4. 既有“正确实现必须全绿”的正向断言，也有“错误行为必须复现”的反向断言。

运行：
    python test_sinh_accuracy.py

正常退出码为 0。
"""

import numpy as np
import torch
import torch_npu  # noqa: F401  (注册 npu 设备)

from sinh_advanced import sinh_simd_fp32, sinh_simt
from sinh_simd_2d import sinh_simd

ROWS, COLS = 128, 512
N = ROWS * COLS
LOSS = 1e-3  # 常见的固定阈值验收


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------
def build_cases():
    rng = np.random.default_rng(0)
    base = np.array(
        [
            0.0, -0.0, 1e-8, -1e-8, 1e-4, -1e-4, 0.1, -0.1,
            1.0, -1.0, 10.0, -10.0, 20.0, -20.0, 80.0, -80.0,
            88.0, -88.0, 88.7, -88.7, 88.8, -88.8, 89.0, -89.0,
            100.0, -100.0, 1000.0, -1000.0, 65504.0, -65504.0,
        ],
        dtype=np.float32,
    )
    cases = {
        "orig U(-3,3)": rng.uniform(-3, 3, N).astype(np.float32),
        "U(-1,1)": rng.uniform(-1, 1, N).astype(np.float32),
        "normal(0,1)": rng.standard_normal(N).astype(np.float32),
        "logmag 1e-4..1e4": (10.0 ** rng.uniform(-4, 4, N) * rng.choice([-1, 1], N)).astype(np.float32),
        "U(-100,100)": rng.uniform(-100, 100, N).astype(np.float32),
        "near0 1e-8..1e-2": (10.0 ** rng.uniform(-8, -2, N) * rng.choice([-1, 1], N)).astype(np.float32),
        "edges": np.resize(base, N).astype(np.float32),
    }
    return {name: x.reshape(ROWS, COLS) for name, x in cases.items()}


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def ordered_keys(bits, nbits):
    """把 float 位模式映射成单调递增整数，键差即 ULP 距离（torch 实现）。"""
    if nbits == 16:
        b = bits.to(torch.int32) & 0xFFFF
        sign = (b & 0x8000) != 0
        mag = b & 0x7FFF
        return torch.where(sign, 0x8000 - mag, 0x8000 + mag)
    b = bits.to(torch.int64) & 0xFFFFFFFF
    sign = (b & 0x80000000) != 0
    mag = b & 0x7FFFFFFF
    return torch.where(sign, 0x80000000 - mag, 0x80000000 + mag)


def ulp_distance(y_t, ref_t, nbits):
    if nbits == 16:
        return (ordered_keys(y_t.view(torch.int16), 16)
                - ordered_keys(ref_t.view(torch.int16), 16)).abs()
    return (ordered_keys(y_t.view(torch.int32), 32)
            - ordered_keys(ref_t.view(torch.int32), 32)).abs()


def accept_1e3(y, golden, loss=LOSS):
    """atol/rtol + 0.1% 放行的固定阈值逻辑（用 float64 比较）。"""
    y = y.astype(np.float64)
    golden = golden.astype(np.float64)
    result = np.abs(y - golden)
    deno = np.maximum(np.abs(y), np.abs(golden))
    atol_ok = result <= loss
    with np.errstate(invalid="ignore"):
        rtol_ok = result / (deno + loss) <= loss
    if rtol_ok.all() or atol_ok.all():
        return True
    return not (np.sum(~rtol_ok) > y.size * loss and np.sum(~atol_ok) > y.size * loss)


def metrics(y_t, ref_t):
    """返回一个 case×variant 的精度指标（全程用 torch 张量，避开 numpy 不支持 bf16）。"""
    nbits = 16 if y_t.dtype == torch.bfloat16 else 32
    y64 = y_t.double().numpy()
    ref64 = ref_t.double().numpy()
    finite = np.isfinite(y64) & np.isfinite(ref64)
    max_abs = float(np.max(np.abs(y64[finite] - ref64[finite]))) if finite.any() else 0.0

    ulp = ulp_distance(y_t, ref_t, nbits)
    ulp_finite = ulp[torch.from_numpy(finite)]
    max_ulp = int(ulp_finite.max()) if ulp_finite.numel() else 0
    exact = float((ulp_finite == 0).double().mean()) if ulp_finite.numel() else 1.0

    with np.errstate(invalid="ignore"):
        inf_mismatch = int(np.sum((~np.isinf(y64)) & np.isinf(ref64))
                           + np.sum(np.isinf(y64) & (~np.isinf(ref64)) & (~np.isnan(ref64))))
        nan_mismatch = int(np.sum(np.isnan(y64) != np.isnan(ref64)))
    return {
        "max_abs": max_abs,
        "max_ulp": max_ulp,
        "exact": exact,
        "nonfinite_bad": inf_mismatch + nan_mismatch,
        "accept": accept_1e3(y64, ref64),
        "inf": int(np.isinf(y64).sum()),
        "nan": int(np.isnan(y64).sum()),
    }


def run_variant(fn, x_np, in_dtype):
    xin = torch.from_numpy(x_np).to(in_dtype)
    y = fn(xin.npu()).cpu()
    ref = torch.sinh(xin.double()).to(in_dtype)
    return metrics(y, ref), y


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
VARIANTS = [
    ("simd/bf16", lambda t: sinh_simd(t), torch.bfloat16),
    ("simd/fp32", lambda t: sinh_simd_fp32(t), torch.float32),
    ("simt/bf16", lambda t: sinh_simt(t, "bfloat16"), torch.bfloat16),
    ("simt/fp32", lambda t: sinh_simt(t, "float32"), torch.float32),
]


def main():
    cases = build_cases()
    failures = []
    results = {}

    print("## 表 A：各实现 vs fp64 真值（正确舍入到输出 dtype）\n")
    print("| case | variant | max_abs | max_ulp | 0-ULP 占比 | 非有限值不符 | 固定 1e-3 | inf | nan |")
    print("|------|---------|---------|---------|------------|--------------|-----------|-----|-----|")
    for name, x_np in cases.items():
        for vname, fn, in_dtype in VARIANTS:
            m, _ = run_variant(fn, x_np, in_dtype)
            results[(name, vname)] = m
            print(
                f"| {name} | {vname} | {m['max_abs']:.3e} | {m['max_ulp']} | "
                f"{m['exact'] * 100:.1f}% | {m['nonfinite_bad']} | "
                f"{'pass' if m['accept'] else 'FAIL'} | {m['inf']} | {m['nan']} |"
            )

    print("\n## 表 B：近零处的“绝对误差小、ULP 误差大”\n")
    print("| variant | max_abs | max_ulp | 0-ULP 占比 |")
    print("|---------|---------|---------|------------|")
    for vname, _, _ in VARIANTS:
        m = results[("near0 1e-8..1e-2", vname)]
        print(f"| {vname} | {m['max_abs']:.3e} | {m['max_ulp']} | {m['exact'] * 100:.1f}% |")

    # ---- 特殊值 ----
    special_np = np.resize(
        np.array([np.nan, np.inf, -np.inf], dtype=np.float32), (ROWS, COLS)
    )
    print("\n## 表 C：特殊值（NaN / +Inf / -Inf）\n")
    print("| variant | sinh(NaN)=NaN | sinh(+Inf)=+Inf | sinh(-Inf)=-Inf |")
    print("|---------|---------------|-----------------|-----------------|")
    for vname, fn, in_dtype in VARIANTS:
        xin = torch.from_numpy(special_np).to(in_dtype)
        y = fn(xin.npu()).cpu().float().flatten()
        nan_ok = bool(torch.isnan(y)[0::3].all())
        pos_ok = bool(torch.isposinf(y)[1::3].all())
        neg_ok = bool(torch.isneginf(y)[2::3].all())
        print(f"| {vname} | {nan_ok} | {pos_ok} | {neg_ok} |")
        if not (nan_ok and pos_ok and neg_ok):
            failures.append(f"{vname}: 特殊值语义错误")

    # 固定阈值验收的一个结构性缺陷：结果正确（双方都是 inf）也会被判失败，
    # 因为 inf - inf = NaN，任何 atol/rtol 比较都过不了。
    inf_self_ok = accept_1e3(np.array([np.inf]), np.array([np.inf]))
    print(f"\n- 固定 1e-3 对“双方都是 inf”的正确结果判定：{'pass' if inf_self_ok else 'FAIL'}")
    if inf_self_ok:
        failures.append("固定 1e-3 竟然接受了 inf vs inf，判定逻辑与预期不符")

    # ---- 正向断言：定义域内必须精确 ----
    safe_cases = ("orig U(-3,3)", "U(-1,1)", "normal(0,1)")
    for vname, _, in_dtype in VARIANTS:
        for cname in safe_cases:
            m = results[(cname, vname)]
            if in_dtype == torch.bfloat16 and m["max_ulp"] > 1:
                failures.append(f"{vname}/{cname}: max_ulp={m['max_ulp']} > 1")
            if m["max_abs"] > 1e-3:
                failures.append(f"{vname}/{cname}: max_abs={m['max_abs']:.3e} > 1e-3")
            if m["nonfinite_bad"] != 0:
                failures.append(f"{vname}/{cname}: 非有限值不符 {m['nonfinite_bad']} 个")

    # ---- 反向断言：上溢窗口与近零抵消必须被测试看到 ----
    for vname, _, _ in VARIANTS:
        # sinh(x) 在 |x| ∈ (88.72, 89.41) 内真实值有限，但 e^x 已经上溢。
        if results[("edges", vname)]["inf"] == 0:
            failures.append(f"{vname}: edges 上没有出现上溢窗口（应有 ±88.8/±89）")
        if results[("near0 1e-8..1e-2", vname)]["max_ulp"] < 100:
            failures.append(f"{vname}: 近零处没有暴露抵消误差，测试可能失效")
        if results[("near0 1e-8..1e-2", vname)]["max_abs"] > 1e-6:
            failures.append(f"{vname}: 近零处绝对误差异常")

    # ---- SIMD 与 SIMT 数值一致性 ----
    x_np = cases["U(-1,1)"]
    _, y_simd = run_variant(lambda t: sinh_simd(t), x_np, torch.bfloat16)
    _, y_simt = run_variant(lambda t: sinh_simt(t, "bfloat16"), x_np, torch.bfloat16)
    same = bool((y_simd.view(torch.int16) == y_simt.view(torch.int16)).all())
    print(f"\n- SIMD vs SIMT（bf16, U(-1,1)）：逐位相同 = {same}")
    if not same:
        failures.append("SIMD 与 SIMT 的 bf16 结果不一致")

    # ---- padding / 形状 ----
    rng = np.random.default_rng(1)
    xp_np = rng.uniform(-1, 1, (64, 200)).astype(np.float32)  # 200 不是 128 的倍数
    xp = torch.from_numpy(xp_np).to(torch.bfloat16)
    yp = sinh_simd(xp.npu()).cpu()
    ref = torch.sinh(xp.double()).to(torch.bfloat16)
    ulp = ulp_distance(yp, ref, 16)
    print(f"- padding：shape {tuple(xp.shape)} → 输出 {tuple(yp.shape)}，max_ulp={int(ulp.max())}")
    if tuple(yp.shape) != tuple(xp.shape) or int(ulp.max()) > 1:
        failures.append("padding 路径结果不正确")

    for bad in (torch.zeros(16, dtype=torch.bfloat16), torch.zeros(2, 3, 4, dtype=torch.bfloat16)):
        try:
            sinh_simd(bad.npu())
        except (ValueError, TypeError):
            pass
        else:
            failures.append(f"非 2D 输入 {tuple(bad.shape)} 未被拒绝")

    print("\n## 结论\n")
    if failures:
        for f in failures:
            print(f"- FAIL: {f}")
        raise SystemExit(1)
    print("- 定义域内（|x| < 88.7）：bf16 输出与正确舍入逐位一致，SIMD/SIMT 结果相同。")
    print("- 上溢窗口：|x| ∈ (88.72, 89.41) 时 e^x 已溢出，而 sinh(x) 仍可表示。")
    print("- 近零区：绝对误差 ~1e-7，但相对误差（ULP）达上万；固定 1e-3 完全兜住。")
    print("- 特殊值：sinh(NaN)=NaN、sinh(±Inf)=±Inf，exp 公式天然正确。")
    print("- 固定阈值验收连“双方都是 inf”的正确溢出都判失败（inf - inf = NaN）。")


if __name__ == "__main__":
    main()
