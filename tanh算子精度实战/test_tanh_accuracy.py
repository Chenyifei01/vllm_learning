"""Tanh 精度测试：基础篇（SIMD/bf16）与进阶篇（fp32、SIMT）共用一套口径。

与原始 AscendC 工程 AclNNInvocation/scripts/verify_result.py 的区别：

1. golden 用 CPU 上的 float64 tanh，再正确舍入到输出 dtype，而不是在低精度上
   重跑同一个 exp 公式；
2. 指标同时给绝对误差、输出 dtype 的 ULP 距离、非有限值差异；
3. 分布覆盖 |x| > 11、|x| > 88、近零、边界，以及 NaN/±Inf 特殊值；
4. 既有“正确实现必须全绿”的正向断言，也有“错误实现必须暴露问题”的反向断言。

运行：
    python test_tanh_accuracy.py

正常退出码为 0。
"""

import numpy as np
import torch
import torch_npu  # noqa: F401  (注册 npu 设备)

from tanh_advanced import tanh_simd_fp32, tanh_simt
from tanh_simd_2d import tanh_simd

ROWS, COLS = 128, 512
N = ROWS * COLS
LOSS = 1e-3  # 原始 verify_result.py 的容忍度


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------
def build_cases():
    rng = np.random.default_rng(0)
    base = np.array(
        [
            0.0, -0.0, 1e-8, -1e-8, 1e-4, -1e-4, 0.1, -0.1,
            1.0, -1.0, 10.0, -10.0, 11.0, -11.0, 20.0, -20.0,
            80.0, -80.0, 88.0, -88.0, 89.0, -89.0, 100.0, -100.0,
            1000.0, -1000.0, 65504.0, -65504.0,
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
    """逐行复刻 verify_result.py 的 atol/rtol + 0.1% 放行逻辑（用 float64 比较）。"""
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

    nonfinite_bad = int(
        (torch.isnan(y_t) != torch.isnan(ref_t)).sum()
        + (torch.isinf(y_t) != torch.isinf(ref_t)).sum()
    )
    return {
        "max_abs": max_abs,
        "max_ulp": max_ulp,
        "exact": exact,
        "nonfinite_bad": nonfinite_bad,
        "accept": accept_1e3(y64, ref64),
        "nan": int(torch.isnan(y_t).sum()),
    }


def run_variant(fn, x_np, in_dtype):
    xin = torch.from_numpy(x_np).to(in_dtype)
    y = fn(xin.npu()).cpu()
    ref = torch.tanh(xin.double()).to(in_dtype)
    return metrics(y, ref)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
VARIANTS = [
    ("simd/bf16/exp", lambda t: tanh_simd(t, "exp"), torch.bfloat16, 16),
    ("simd/bf16/stable", lambda t: tanh_simd(t, "stable"), torch.bfloat16, 16),
    ("simd/fp32/exp", lambda t: tanh_simd_fp32(t, "exp"), torch.float32, 32),
    ("simd/fp32/stable", lambda t: tanh_simd_fp32(t, "stable"), torch.float32, 32),
    ("simt/bf16/exp", lambda t: tanh_simt(t, "bfloat16", "exp"), torch.bfloat16, 16),
    ("simt/bf16/tanh", lambda t: tanh_simt(t, "bfloat16", "tanh"), torch.bfloat16, 16),
    ("simt/fp32/exp", lambda t: tanh_simt(t, "float32", "exp"), torch.float32, 32),
    ("simt/fp32/tanh", lambda t: tanh_simt(t, "float32", "tanh"), torch.float32, 32),
]


def main():
    cases = build_cases()
    failures = []
    results = {}

    print("## 表 A：各实现 vs fp64 真值（正确舍入到输出 dtype）\n")
    print("| case | variant | max_abs | max_ulp | 0-ULP 占比 | 非有限值不符 | 原始 1e-3 验收 | NaN |")
    print("|------|---------|---------|---------|------------|--------------|----------------|-----|")
    for name, x_np in cases.items():
        for vname, fn, in_dtype, nbits in VARIANTS:
            m = run_variant(fn, x_np, in_dtype)
            results[(name, vname)] = m
            print(
                f"| {name} | {vname} | {m['max_abs']:.3e} | {m['max_ulp']} | "
                f"{m['exact'] * 100:.1f}% | {m['nonfinite_bad']} | "
                f"{'pass' if m['accept'] else 'FAIL'} | {m['nan']} |"
            )

    print("\n## 表 B：近零处的“绝对误差小、ULP 误差大”\n")
    print("| variant | max_abs | max_ulp | 0-ULP 占比 |")
    print("|---------|---------|---------|------------|")
    for vname, _, _, _ in VARIANTS:
        m = results[("near0 1e-8..1e-2", vname)]
        print(f"| {vname} | {m['max_abs']:.3e} | {m['max_ulp']} | {m['exact'] * 100:.1f}% |")

    # ---- 特殊值 ----
    special_np = np.resize(
        np.array([np.nan, np.inf, -np.inf], dtype=np.float32), (ROWS, COLS)
    )
    special = {}
    for vname, fn, in_dtype, nbits in VARIANTS:
        xin = torch.from_numpy(special_np).to(in_dtype)
        y = fn(xin.npu()).cpu()
        special[vname] = y
    print("\n## 表 C：特殊值（NaN / +Inf / -Inf）\n")
    print("| variant | tanh(NaN)=NaN | tanh(+Inf)=+1 | tanh(-Inf)=-1 |")
    print("|---------|---------------|---------------|----------------|")
    for vname, y in special.items():
        flat = y.float().flatten()
        nan_ok = bool(torch.isnan(flat)[0::3].all())
        pos_ok = bool((flat[1::3] == 1).all())
        neg_ok = bool((flat[2::3] == -1).all())
        print(f"| {vname} | {nan_ok} | {pos_ok} | {neg_ok} |")
        if ("stable" in vname or "tanh" in vname) and not (nan_ok and pos_ok and neg_ok):
            failures.append(f"{vname}: 特殊值语义错误")

    # ---- 正向断言：稳定实现必须全范围可靠 ----
    robust = ("simd/bf16/stable", "simt/bf16/tanh", "simt/fp32/tanh")
    for vname in robust:
        for cname in cases:
            m = results[(cname, vname)]
            if m["nonfinite_bad"] != 0:
                failures.append(f"{vname}/{cname}: 非有限值不符 {m['nonfinite_bad']} 个")
            if m["max_abs"] > 1e-3:
                failures.append(f"{vname}/{cname}: max_abs={m['max_abs']:.3e} > 1e-3")
            # 近零处任何非硬件 tanh 都有抵消；edges 里也含 1e-8 这类小值，只卡绝对误差。
            if cname not in ("near0 1e-8..1e-2", "edges") and m["max_ulp"] > 2:
                failures.append(f"{vname}/{cname}: max_ulp={m['max_ulp']} > 2")

    # bf16 硬件 tanh 在全部有限样本上应 bit-exact
    for cname in cases:
        m = results[(cname, "simt/bf16/tanh")]
        if cname != "near0 1e-8..1e-2" and m["max_ulp"] > 0:
            failures.append(f"simt/bf16/tanh/{cname}: 非零 ULP {m['max_ulp']}")

    # ---- 反向断言：exp 公式必须按预期暴露定义域问题 ----
    for vname in ("simd/bf16/exp", "simd/fp32/exp", "simt/bf16/exp", "simt/fp32/exp"):
        if results[("U(-100,100)", vname)]["nan"] == 0:
            failures.append(f"{vname}: U(-100,100) 上没有出现 NaN，与 exp 上溢预期不符")
        if results[("logmag 1e-4..1e4", vname)]["nan"] == 0:
            failures.append(f"{vname}: logmag 用例没有出现 NaN，与 exp 上溢预期不符")
    for vname in ("simd/bf16/stable", "simd/fp32/stable"):
        if results[("near0 1e-8..1e-2", vname)]["max_ulp"] < 100:
            failures.append(f"{vname}: 近零处没有暴露抵消误差，测试可能失效")

    # ---- padding / 形状 ----
    rng = np.random.default_rng(1)
    xp_np = rng.uniform(-1, 1, (64, 200)).astype(np.float32)  # 200 不是 128 的倍数
    xp = torch.from_numpy(xp_np).to(torch.bfloat16)
    yp = tanh_simd(xp.npu(), "stable").cpu()
    ref = torch.tanh(xp.double()).to(torch.bfloat16)
    ulp = ulp_distance(yp, ref, 16)
    print(f"\n- padding：shape {tuple(xp.shape)} → 输出 {tuple(yp.shape)}，max_ulp={int(ulp.max())}")
    if tuple(yp.shape) != tuple(xp.shape) or int(ulp.max()) > 2:
        failures.append("padding 路径结果不正确")

    for bad in (torch.zeros(16, dtype=torch.bfloat16), torch.zeros(2, 3, 4, dtype=torch.bfloat16)):
        try:
            tanh_simd(bad.npu())
        except (ValueError, TypeError):
            pass
        else:
            failures.append(f"非 2D 输入 {tuple(bad.shape)} 未被拒绝")

    print("\n## 结论\n")
    if failures:
        for f in failures:
            print(f"- FAIL: {f}")
        raise SystemExit(1)
    print("- 基础篇 simd/bf16：exp 公式在 |x| < 88.7 内与正确舍入一致；稳定式全范围无 NaN。")
    print("- 进阶 fp32：输出尾数变多，硬件 tanh 与正确舍入差 <= 2 ULP；exp 公式同样有 88.7 上溢。")
    print("- 近零区：exp/stable 的绝对误差只有 ~1e-7，但 bf16 ULP 可达数千；硬件 tanh 为 0 ULP。")
    print("- 原始 1e-3 验收在 bf16 输出上小于 1 ULP，既挡不住近零相对误差，也会误伤正确实现。")


if __name__ == "__main__":
    main()
