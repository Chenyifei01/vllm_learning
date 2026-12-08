"""Tanh 精度测试套件：拿 fp64 真值当基准，对比四种计算路径。

与原始 AscendC 工程 AclNNInvocation/scripts/verify_result.py 的区别有三点：

1. golden 用 CPU 上的 float64 计算，而不是在 fp16 上跑同一个 exp 公式；
2. 指标同时给绝对误差、fp16 ULP 误差和非有限值差异；
3. 测试分布除了原始的 U(-3,3)，还覆盖 |x| > 11、|x| > 88、近零、次正规和边界值。

运行：
    python test_tanh_accuracy.py

脚本会打印报告；末尾对“正确实现”做断言，任一失败则以非零码退出。
"""

import numpy as np
import torch
import torch_npu  # noqa: F401  (注册 npu 设备)

from tanh_tilelang import MODES, tanh

N = 64 * 1024
LOSS = 1e-3  # 原始 verify_result.py 的容忍度


def build_cases():
    rng = np.random.default_rng(0)
    base = np.array(
        [
            0.0, -0.0, 1e-8, -1e-8, 1e-4, -1e-4, 0.1, -0.1,
            1.0, -1.0, 10.0, -10.0, 11.0, -11.0, 20.0, -20.0,
            80.0, -80.0, 88.0, -88.0, 89.0, -89.0, 100.0, -100.0,
            1000.0, -1000.0, 65504.0, -65504.0,
        ],
        dtype=np.float16,
    )
    return {
        "orig U(-3,3)": rng.uniform(-3, 3, N).astype(np.float16),
        "U(-1,1)": rng.uniform(-1, 1, N).astype(np.float16),
        "normal(0,1)": rng.standard_normal(N).astype(np.float16),
        "logmag 1e-4..1e4": (10.0 ** rng.uniform(-4, 4, N) * rng.choice([-1, 1], N)).astype(np.float16),
        "U(-100,100)": rng.uniform(-100, 100, N).astype(np.float16),
        "near0 1e-8..1e-2": (10.0 ** rng.uniform(-8, -2, N) * rng.choice([-1, 1], N)).astype(np.float16),
        "edges": np.resize(base, N).astype(np.float16),
    }


def ordered_keys(bits):
    """把 fp16 位模式映射成单调递增的整数，便于直接算 ULP 距离。"""
    bits = bits.astype(np.uint16)
    sign = (bits & 0x8000).astype(bool)
    mag = bits & 0x7FFF
    return np.where(sign, 0x8000 - mag, 0x8000 + mag).astype(np.int32)


def ascendc_verify(real, golden, loss=LOSS):
    """逐行复刻 AclNNInvocation/scripts/verify_result.py 的判定逻辑。"""
    real = real.astype(np.float16)
    golden = golden.astype(np.float16)
    result = np.abs(real - golden)
    deno = np.maximum(np.abs(real), np.abs(golden))
    result_atol = np.less_equal(result, loss)
    with np.errstate(invalid="ignore"):
        result_rtol = np.less_equal(result / np.add(deno, np.float16(loss)), loss)
    if result_rtol.all() or result_atol.all():
        return True
    bad_rtol = np.sum(result_rtol == False)  # noqa: E712
    bad_atol = np.sum(result_atol == False)  # noqa: E712
    return not (bad_rtol > real.size * loss and bad_atol > real.size * loss)


def evaluate(y, x, ref64):
    """返回一个 case×mode 的精度指标。"""
    y = y.astype(np.float16)
    ref16 = torch.tanh(torch.from_numpy(x.astype(np.float64))).to(torch.float16).numpy()

    y64 = y.astype(np.float64)
    finite = np.isfinite(ref64) & np.isfinite(y64) & ~np.isnan(ref64)
    max_abs = np.max(np.abs(y64[finite] - ref64[finite])) if finite.any() else 0.0

    ulp = np.abs(ordered_keys(y.view(np.uint16)) - ordered_keys(ref16.view(np.uint16)))
    ulp_finite = ulp[finite]
    max_ulp = int(ulp_finite.max()) if ulp_finite.size else 0
    exact = float(np.mean(ulp_finite == 0)) if ulp_finite.size else 1.0

    nonfinite_bad = int(np.sum(np.isnan(y) != np.isnan(ref64)) + np.sum(np.isinf(y) != np.isinf(ref64)))
    return {
        "max_abs": max_abs,
        "max_ulp": max_ulp,
        "exact": exact,
        "nonfinite_bad": nonfinite_bad,
        "verify_pass": ascendc_verify(y, ref16),
        "nan": int(np.isnan(y).sum()),
    }


def golden_trap(x, ref64):
    """演示原始 gen_data.py 的 fp16 golden 自己有多准（或多不准）。"""
    g16 = ((np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))).astype(np.float16)
    ref16 = torch.tanh(torch.from_numpy(x.astype(np.float64))).to(torch.float16).numpy()
    finite = np.isfinite(g16) & ~np.isnan(ref16)
    ulp = np.abs(ordered_keys(g16.view(np.uint16)) - ordered_keys(ref16.view(np.uint16)))
    return {
        "max_abs": float(np.max(np.abs(g16[finite].astype(np.float64) - ref64[finite]))),
        "max_ulp": int(ulp[finite].max()) if finite.any() else 0,
        "exact": float(np.mean(ulp[finite] == 0)) if finite.any() else 1.0,
        "nan": int(np.isnan(g16).sum()),
    }


def main():
    cases = build_cases()
    failures = []

    print("## 表 A：四种实现 vs fp64 真值\n")
    header = "| case | mode | max_abs | max_ulp | 0-ULP 占比 | 非有限值不符 | 原验收 | NaN 数 |"
    print(header)
    print("|------|------|---------|---------|------------|--------------|--------|--------|")

    results = {}
    for name, x in cases.items():
        ref64 = torch.tanh(torch.from_numpy(x.astype(np.float64))).numpy()
        xt = torch.from_numpy(x).to("npu")
        for mode in MODES:
            with torch.no_grad():
                y = tanh(xt, mode=mode).cpu().numpy()
            m = evaluate(y, x, ref64)
            results[(name, mode)] = m
            print(
                f"| {name} | {mode} | {m['max_abs']:.3e} | {m['max_ulp']} | "
                f"{m['exact'] * 100:.1f}% | {m['nonfinite_bad']} | "
                f"{'pass' if m['verify_pass'] else 'FAIL'} | {m['nan']} |"
            )

    print("\n## 表 B：原始 fp16 golden 的自检（U(-3,3)，与 gen_data.py 同公式）\n")
    x = cases["orig U(-3,3)"]
    ref64 = torch.tanh(torch.from_numpy(x.astype(np.float64))).numpy()
    g = golden_trap(x, ref64)
    print(f"- fp16 golden vs fp64：max_abs={g['max_abs']:.3e}, max_ulp={g['max_ulp']}, 0-ULP={g['exact'] * 100:.1f}%")
    big = np.array([11.1, -11.1, 12.0, -12.0], dtype=np.float16)
    with np.errstate(over="ignore", invalid="ignore"):
        gbig = ((np.exp(big) - np.exp(-big)) / (np.exp(big) + np.exp(-big))).astype(np.float16)
    print(f"- 同一 golden 公式在 x=±11.1/±12 上得到：{gbig.tolist()}（真值应为 ±1）")

    # 特殊值单独检查：原始验收脚本不处理 NaN，混进正式用例会把表 A 的判定带偏。
    special = np.resize(np.array([np.nan, np.inf, -np.inf], dtype=np.float16), N)
    y_special = tanh(torch.from_numpy(special).to("npu"), mode="intrinsic").cpu().numpy()
    nan_ok = bool(np.isnan(y_special[0::3]).all())
    inf_ok = bool((y_special[1::3] == 1).all() and (y_special[2::3] == -1).all())
    print(f"- 特殊值：tanh(NaN)=NaN {nan_ok}，tanh(+inf)=+1 且 tanh(-inf)=-1 {inf_ok}")

    # ---- 断言：正确实现必须全范围可靠 ----
    for mode in ("stable", "intrinsic"):
        for name in cases:
            m = results[(name, mode)]
            if m["nonfinite_bad"] != 0:
                failures.append(f"{mode}/{name}: 非有限值不符 {m['nonfinite_bad']} 个")
            if m["max_ulp"] > 1:
                failures.append(f"{mode}/{name}: max_ulp={m['max_ulp']} > 1")
            if not m["verify_pass"]:
                failures.append(f"{mode}/{name}: 未通过原始验收口径")

    # ---- 断言：两个错误实现必须暴露原测试覆盖不到的问题 ----
    if results[("U(-100,100)", "exp32")]["nan"] == 0:
        failures.append("exp32 在 U(-100,100) 上没有出现 NaN，与 exp 溢出预期不符")
    if results[("orig U(-3,3)", "fp16")]["max_ulp"] < 100:
        failures.append("fp16 版本在 U(-3,3) 上没有暴露近零 ULP 误差")
    if not (nan_ok and inf_ok):
        failures.append("特殊值语义不正确（NaN/±inf）")

    # ---- padding 路径 ----
    n = 20000  # 不是 8*2048=16384 的整数倍，走 padding
    rng = np.random.default_rng(1)
    xp = rng.uniform(-5, 5, n).astype(np.float16)
    yp = tanh(torch.from_numpy(xp).to("npu"), mode="intrinsic").cpu().numpy()
    ref = torch.tanh(torch.from_numpy(xp.astype(np.float64))).to(torch.float16).numpy()
    ulp = np.abs(ordered_keys(yp.view(np.uint16)) - ordered_keys(ref.view(np.uint16)))
    print(f"\n- padding 路径：n={n}（padding 到 32768），max_ulp={int(ulp.max())}, shape 保持={yp.shape == xp.shape}")
    if yp.shape != xp.shape or ulp.max() > 1:
        failures.append("padding 路径结果不正确")

    print("\n## 结论\n")
    if failures:
        for f in failures:
            print(f"- FAIL: {f}")
        raise SystemExit(1)
    print("- stable / intrinsic：全范围无非有限值错误，误差 <= 1 ULP，通过原始验收口径。")
    print("- exp32：原分布能过，|x| > 88.7 溢出为 NaN，说明原测试分布没有覆盖真实输入域。")
    print("- fp16：原分布的 ULP 误差已达数千，但原始 1e-3 验收仍然放行；|x| > 11 溢出。")


if __name__ == "__main__":
    main()
