"""Generate tiled Cube-to-Vector MatMul + ReLU on Ascend 950."""

from ..evaluator import require
from . import cv_contract
from .routes import inspect_routes


def _emit(v, m, k, n, pre_relu=False, *, via_gm=None):
    name = v.get("symbol", f"tl_cv_v{v['id']}")
    bm, bn, blocks = v["tile"], v["width"], v["blocks"]
    tiles = (m // bm) * (n // bn)
    steps = tiles // blocks
    loop = f"T.serial({steps})" if v["stages"] == 1 else f"T.Pipelined({steps}, num_stages=2)"
    buffers = ""
    argument = reshape = ""
    receive = "T.dual_copy(positive, left)"
    send = "T.dual_copy(acc, half)"
    if via_gm is not None:
        require(steps == 1 and blocks == tiles and v["stages"] == 1 and v["reuse"] == "none",
                "GM 对照每个逻辑块只能处理一个 tile")
        if via_gm == "cv":
            rows, width, dtype = m, n, "float32"
            target = f"tmp[row:row + {bm}, col:col + {bn}]"
            send = f"T.copy(acc, {target})\n                T.dual_copy({target}, half)"
        else:
            require(pre_relu and via_gm == "vc", "只有前置 ReLU 才有 UB 到 L1 的交接")
            # Different output column tiles must never race on the same scratch rows.
            rows, width, dtype = blocks * bm, k, "float16"
            target = f"tmp[bx * {bm}:bx * {bm} + {bm}, :]"
            receive = f"T.dual_copy(positive, {target})\n                T.copy({target}, left)"
        argument = f'                   scratch: T.Tensor(({rows * width},), "{dtype}"),\n'
        reshape = f"        tmp = T.reshape(scratch, ({rows}, {width}))\n"
    read_left = f"T.copy(a[row:row + {bm}, :], left)"
    read_right = f"T.copy(b[:, col:col + {bn}], right, transpose=True)"
    if pre_relu:
        buffers = f"""
            raw = T.alloc_shared(({bm // 2}, {k}), "float16")
            positive = T.alloc_shared(({bm // 2}, {k}), "float16")"""
        read_left = f'''T.dual_copy(a[row:row + {bm}, :], raw)
                with T.SimdVF():
                    active = T.simd.pset(16)
                    low = T.simd.vdup(0.0, T.float16, active)
                    for r in T.serial({bm // 2}):
                        data = T.simd.vld(raw[r, 0])
                        rectified = T.simd.vmax(data, low, active)
                        T.simd.vsts(positive[r, 0], rectified, active)
                {receive}'''
    fixed = ""
    if v.get("reuse") == "left":
        fixed = (f"\n            row = (bx % {m // bm}) * {bm}\n            "
                 + read_left.replace("\n    ", "\n"))
        copies = f"col = (step * {blocks // (m // bm)} + bx // {m // bm}) * {bn}\n                {read_right}"
    elif v.get("reuse") == "right":
        fixed = f"\n            col = (bx % {n // bn}) * {bn}\n            {read_right}"
        copies = f"row = (step * {blocks // (n // bn)} + bx // {n // bn}) * {bm}\n                {read_left}"
    else:
        copies = f'''work = step * {blocks} + bx
                row = (work // {n // bn}) * {bm}
                col = (work % {n // bn}) * {bn}
                {read_left}
                {read_right}'''
    return f'''import tilelang
import tilelang.ascend.language as T


def build():
    @T.prim_func
    def {name}(x: T.Tensor(({m * k},), "float16"),
                   w: T.Tensor(({k * n},), "float16"),
{argument}                   out: T.Tensor(({m * n},), "float32")):
        a = T.reshape(x, ({m}, {k}))
        b = T.reshape(w, ({k}, {n}))
{reshape}        y = T.reshape(out, ({m}, {n}))
        with T.Kernel({blocks}) as bx:
            left = T.alloc_l1(({bm}, {k}), "float16")
            right = T.alloc_l1(({bn}, {k}), "float16")
            acc = T.alloc_l0c(({bm}, {bn}), "float32")
            half = T.alloc_shared(({bm // 2}, {bn}), "float32")
            dst = T.alloc_shared(({bm // 2}, {bn}), "float32"){buffers}{fixed}
            for step in {loop}:
                {copies}
                T.gemm(left, right, acc, transpose_B=True, clear_accum=True)
                {send}
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    zero = T.simd.vdup(0.0, T.float32, mask)
                    for j in T.serial({bm * bn // 128}):
                        value = T.simd.vld(half[j // {bn // 64}, (j % {bn // 64}) * 64])
                        result = T.simd.vmax(value, zero, mask)
                        T.simd.vsts(dst[j // {bn // 64}, (j % {bn // 64}) * 64], result, mask)
                T.dual_copy(dst, y[row:row + {bm}, col:col + {bn}])

    return tilelang.compile({name}, pass_configs={{tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True}})
'''


def _candidate(design, index, bm, bn, blocks, depth, reuse):
    m, k, n = design["m"], design["k"], design["n"]
    pre = design["pre_relu"]
    tiles = (m // bm) * (n // bn)
    if tiles % blocks or tiles // blocks < depth:
        return None
    if reuse != "none":
        groups = m // bm if reuse == "left" else n // bn
        if blocks % groups or blocks == tiles:
            return None
    # Per AIV: FP32 half-tile input and output, plus the optional pair of
    # half-sized FP16 input buffers. Do not multiply by the number of AIVs.
    left_depth = 1 if reuse == "left" else depth
    right_depth = 1 if reuse == "right" else depth
    ub = bm * bn * 4 * depth + (bm * k * 2 * left_depth if pre else 0)
    if ub > design["target"]["ub_budget_bytes"]:
        return None
    left = bm * k * 2 * (blocks if reuse == "left" else tiles)
    right = bn * k * 2 * (blocks if reuse == "right" else tiles)
    v = dict(id=index, mode="MIX", tile=bm, width=bn, blocks=blocks, stages=depth,
             threads=0, reuse=reuse, pre_relu=pre, ub_bytes=ub,
             l1_bytes=(bm * left_depth + bn * right_depth) * k * 2,
             l0c_bytes=bm * bn * 4 * depth, gm_to_l1_bytes=right if pre else left + right,
             gm_to_ub_bytes=left if pre else 0, ub_to_l1_bytes=left if pre else 0,
             l0c_to_ub_bytes=m * n * 4, ub_to_gm_bytes=m * n * 4)
    v["source"] = _emit(v, m, k, n, pre)
    routes = inspect_routes(v["source"])
    counts = routes["counts"]
    require(counts["L0C->UB"] == counts["UB->GM"] == 1 and counts["UB->L1"] == int(pre)
            and not counts["L0C->GM"] and not counts["unknown"], "直通内核的源和目标存储域不符")
    v["routes"] = routes
    return v


def design(plan):
    shape = cv_contract.match(plan)
    if not shape:
        return None
    m, k, n = shape
    target = plan["spec"]["target"]
    require(type(target.get("ub_budget_bytes")) is int and target["ub_budget_bytes"] > 0
            and target["aic"] <= 1024, "需要有效的 UB 数据预算和 AIC 数")
    variants = []
    spec = dict(kind="matmul_relu", m=m, k=k, n=n, inputs=[m * k, k * n], size=m * n,
                variants=variants, target=target, pre_relu=cv_contract.pre_relu(plan))
    # The tested PTO lowering requires L0C source stride >= N on the M split.
    for bm, bn in ((64, 64), (128, 64), (128, 128)):
        if m % bm or n % bn:
            continue
        tiles = (m // bm) * (n // bn)
        blocks = max(b for b in range(1, min(tiles, target["aic"]) + 1) if tiles % b == 0)
        for depth in (1, 2):
            v = _candidate(spec, len(variants), bm, bn, blocks, depth, "none")
            if v:
                variants.append(v)
    require(variants, "没有满足直通缓冲区和分块约束的候选")
    return spec


def refine(design, profile, winner):
    """First test L1 residency, then vary the number of mixed work groups."""
    hint = profile.get("experiment") or {}
    if (profile.get("issue") or not hint.get("basis")
            or hint.get("direction") not in {"algorithm", "tiling", "pipeline"}):
        return []
    current = design["variants"]
    new = []
    if winner is None:
        for item in current:
            for side in ("left", "right"):
                v = _candidate(design, len(current) + len(new), item["tile"], item["width"],
                               item["blocks"], item["stages"], side)
                if v:
                    new.append(v)
    elif winner:
        best = current[winner]
        # Match the winner's tile and compare the same reuse choices at a
        # second grid. Rows and columns remain exactly partitioned.
        for item in current:
            if (item["tile"], item["width"]) != (best["tile"], best["width"]):
                continue
            blocks = 2 * item["blocks"]
            if blocks <= 1024:
                v = _candidate(design, len(current) + len(new), item["tile"], item["width"],
                               blocks, item["stages"], item["reuse"])
                if v:
                    new.append(v)
    require(len(current) + len(new) <= 24, "MIX 候选数量超过搜索预算")
    return new
