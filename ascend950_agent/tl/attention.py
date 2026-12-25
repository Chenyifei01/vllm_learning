"""Stream exact-shape attention across KV tiles on the 950 MIX path."""

from ..evaluator import require
from . import attention_contract
from .routes import inspect_routes


MAX_VARIANTS = 32


def _partition(tiles, aic):
    """Preserve a uniform schedule if it already minimizes the longest block."""
    blocks = min(tiles, aic)
    uniform = max(b for b in range(1, blocks + 1) if tiles % b == 0)
    rounds = (tiles + blocks - 1) // blocks
    if tiles // uniform == rounds:
        return uniform, None
    # Use one shared loop trip count for Cube and both Vector sub-blocks.
    return blocks, dict(tiles=tiles, blocks=blocks, uniform_blocks=uniform,
                        tiles_by_block=[(tiles + bx) // blocks for bx in range(blocks)])


def _softmax(width, scale, fused, alpha_fused=False):
    """One running maximum and denominator per local row, before the FP16 cast."""
    read = ""
    numer = ""
    for j in range(width // 64):
        read += f'''
                            x{j} = S.vmuls(S.vld(scores[r, {j * 64}]), T.float32({scale!r}), mask)'''
        arg = (f"S.vexpdif(x{j}, maximum, mask)" if fused
               else f"S.vexp(S.vsub(x{j}, maximum, mask), mask)")
        numer += f'''
                            p{j} = {arg}
                            y{j} = S.vcvt(p{j}, T.float16, mask, part=0, sat=False)
                            S.vsts(probs[r, {j * 64}], y{j}, mask, "PK_B32")'''
    peak = "x0" if width == 64 else "S.vmax(x0, x1, mask)"
    mass = "p0" if width == 64 else "S.vadd(p0, p1, mask)"
    alpha = "S.vexpdif(old, maximum, mask)" if alpha_fused else "S.vexp(S.vsub(old, maximum, mask), mask)"
    return f'''                    with T.SimdVF():
                        mask = S.pset(32)
                        one = S.pset(32, "PAT_VL1")
                        for r in T.serial(64):
                            old = S.vld(maxima[r], "BRC_B32")
                            prev = S.vld(sums[r], "BRC_B32"){read}
                            top = S.vdupv(S.vcmax({peak}, mask), mask)
                            maximum = S.vmax(top, old, mask)
                            alpha = {alpha}{numer}
                            total = S.vcadd({mass}, mask)
                            denom = S.vadd(S.vmul(prev, alpha, mask), total, mask)
                            S.vsts(maxima[r], maximum, one, "ONEPT_B32")
                            S.vsts(sums[r], denom, one, "ONEPT_B32")
                            S.vsts(scales[r], alpha, one, "ONEPT_B32")'''


def _emit(v, m, n, scale):
    symbol = f"tl_attention_v{v['id']}"
    blocks, width, depth = v["blocks"], v["width"], v["stages"]
    tiles = m // 128
    trips, slot = str(tiles // blocks), "bx"
    if tiles % blocks:
        # Reverse the slot index so the extra tiles land on high block IDs.
        # Each iteration includes the complete MIX handshake and writeback.
        trips, slot = f"({tiles} + bx) // {blocks}", f"({blocks - 1} - bx)"
    steps = n // width
    loop = f"T.serial({steps})"
    versions = inverse = ""
    norm = "vdiv"
    if depth == 2:
        loop = f'T.Pipelined({steps}, num_stages=2, annotations={{"enable_offset": True}})'
        versions = '''
            T.annotate_buffer_versions({k_l1: 2, v_l1: 2, scores: 2, qk: 2, scales: 2})'''
    if v["reciprocal"]:
        norm = "vmul"
        inverse = '''
                with T.SimdVF():
                    lanes = S.pset(32)
                    ones = S.vdup(1.0, T.float32, lanes)
                    S.vsts(sums[0], S.vdiv(ones, S.vld(sums[0]), lanes), lanes)'''
    return f'''import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def build():
    @T.prim_func
    def {symbol}(q: T.Tensor(({m * 128},), "float16"),
                        k: T.Tensor(({n * 128},), "float16"),
                        v: T.Tensor(({n * 128},), "float16"),
                        out: T.Tensor(({m * 128},), "float32")):
        Q = T.reshape(q, ({m}, 128))
        K = T.reshape(k, ({n}, 128))
        V = T.reshape(v, ({n}, 128))
        O = T.reshape(out, ({m}, 128))
        with T.Kernel({blocks}) as bx:
            q_l1 = T.alloc_l1((128, 128), "float16")
            k_l1 = T.alloc_l1(({width}, 128), "float16")
            p_l1 = T.alloc_l1((128, {width}), "float16")
            v_l1 = T.alloc_l1((128, {width}), "float16")
            qk = T.alloc_l0c((128, {width}), "float32")
            pv = T.alloc_l0c((128, 128), "float32")
            scores = T.alloc_shared((64, {width}), "float32")
            probs = T.alloc_shared((64, {width}), "float16")
            partial = T.alloc_shared((64, 128), "float32")
            acc = T.alloc_shared((64, 128), "float32")
            maxima = T.alloc_shared((64,), "float32")
            sums = T.alloc_shared((64,), "float32")
            scales = T.alloc_shared((64,), "float32"){versions}
            for group in T.serial({trips}):
                row = (group * {blocks} + {slot}) * 128
                T.copy(Q[row:row + 128, :], q_l1)
                with T.SimdVF():
                    init = S.pset(32)
                    zero = S.vdup(0.0, T.float32, init)
                    S.vsts(maxima[0], S.vdup(T.float32(-1.0e30), T.float32, init), init)
                    S.vsts(sums[0], zero, init)
                    for j in T.serial(64):
                        S.vsts(acc[j, 0], zero, init)
                        S.vsts(acc[j, 64], zero, init)
                for item in {loop}:
                    start = item * {width}
                    T.copy(K[start:start + {width}, :], k_l1)
                    T.gemm(q_l1, k_l1, qk, transpose_B=True, clear_accum=True)
                    T.dual_copy(qk, scores)
{_softmax(width, scale, v["fused"], v.get("alpha_fused", False))}
                    T.dual_copy(probs, p_l1)
                    T.copy(V[start:start + {width}, :], v_l1, transpose=True)
                    T.gemm(p_l1, v_l1, pv, transpose_B=True, clear_accum=True)
                    T.dual_copy(pv, partial)
                    with T.SimdVF():
                        active = S.pset(32)
                        for rr in T.serial(64):
                            correction = S.vld(scales[rr], "BRC_B32")
                            for h in T.unroll(2, explicit=True):
                                a = S.vld(acc[rr, h * 64])
                                value = S.vadd(S.vmul(a, correction, active), S.vld(partial[rr, h * 64]), active)
                                S.vsts(acc[rr, h * 64], value, active){inverse}
                with T.SimdVF():
                    full = S.pset(32)
                    for lane in T.serial(64):
                        factor = S.vld(sums[lane], "BRC_B32")
                        for column in T.unroll(2, explicit=True):
                            z = S.{norm}(S.vld(acc[lane, column * 64]), factor, full)
                            S.vsts(acc[lane, column * 64], z, full)
                T.dual_copy(acc, O[row:row + 128, :])

    return tilelang.compile({symbol}, pass_configs={{tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True}})
'''


def _candidate(spec, index, width, depth, fused, reciprocal, alpha_fused=False, *, blocks=None):
    m, n, target = spec["m"], spec["n"], spec["target"]
    rows = m // 128
    if n // width < depth:
        return None
    if blocks is None:
        blocks = spec.get("query_schedule", {}).get("blocks")
    if blocks is None:
        blocks = max(b for b in range(1, min(rows, target["aic"]) + 1) if rows % b == 0)
    require(1 <= blocks <= min(rows, target["aic"]), "查询分块数超过设备或工作量")
    # Per AIV. Only score and rescale buffers are versioned in UB.
    ub = 64 * (128 * 4 * 2 + 2 * 4 + width * 2 + (width + 1) * 4 * depth)
    if ub > target["ub_budget_bytes"]:
        return None
    # GM and cross-core bytes count data for the entire launch, not buffer slots.
    v = dict(id=index, mode="MIX", tile=128, width=width, blocks=blocks, stages=depth,
             threads=0, fused=fused, reciprocal=reciprocal, ub_bytes=ub,
             l1_bytes=128 * 2 * (128 + width * (2 * depth + 1)),
             l0c_bytes=128 * 4 * (width * depth + 128),
             gm_to_l1_bytes=2 * 128 * (m + 2 * rows * n), gm_to_ub_bytes=0,
             l0c_to_ub_bytes=4 * m * (n + 128 * (n // width)), ub_to_l1_bytes=2 * m * n,
             ub_to_gm_bytes=4 * m * 128)
    if spec.get("experiment") == "attention_alpha":
        v["alpha_fused"] = alpha_fused
    v["source"] = _emit(v, m, n, spec["scale"])
    v["routes"] = inspect_routes(v["source"])
    c = v["routes"]["counts"]
    require(c["GM->L1"] == 3 and c["L0C->UB"] == 2 and c["UB->L1"] == c["UB->GM"] == 1
            and not (c["L0C->GM"] or c.get("GM->UB") or c["unknown"]), "注意力内核的片上路径不符")
    return v


def design(plan, *, legacy=False):
    shape = attention_contract.match(plan)
    if not shape:
        return None
    m, n, scale = shape
    target = plan["spec"]["target"]
    require(type(target.get("ub_budget_bytes")) is int and target["ub_budget_bytes"] > 0
            and target["aic"] <= 1024, "需要有效的 UB 数据预算和 AIC 数")
    variants = []
    spec = dict(kind="attention", m=m, n=n, scale=scale, inputs=[m * 128, n * 128, n * 128],
                size=m * 128, variants=variants, target=target)
    blocks, schedule = _partition(m // 128, target["aic"])
    if schedule and not legacy:
        spec["query_schedule"] = schedule
    if schedule and legacy:
        blocks = schedule["uniform_blocks"]
    for width in (128, 64):
        for depth in (1, 2):
            v = _candidate(spec, len(variants), width, depth, False, False, blocks=blocks)
            if v:
                variants.append(v)
    require(variants, "没有满足注意力分块和 UB 预算的候选")
    return spec


def refine(design, profile, winner):
    """Retain every matched control even if the pilot changes across seeds."""
    hint = profile.get("experiment") or {}
    if (profile.get("issue") or not hint.get("basis")
            or hint.get("direction") not in {"algorithm", "tiling", "pipeline"}):
        return []
    current = design["variants"]
    extra = []
    for v in current:
        if v["reciprocal"] or (winner is None and v["fused"]):
            continue
        extra.append(_candidate(design, len(current) + len(extra), v["width"], v["stages"],
                                winner is None or v["fused"], winner is not None))
    if winner is not None and design.get("query_schedule"):
        # Keep matched uniform controls for the fused/reciprocal kernels.
        # Append before alpha variants so the full parent remains a prefix.
        uniform = design["query_schedule"]["uniform_blocks"]
        for v in list(extra):
            if v["fused"] and v["reciprocal"]:
                extra.append(_candidate(design, len(current) + len(extra), v["width"], v["stages"],
                                        True, True, blocks=uniform))
    if winner is not None and design.get("experiment") == "attention_alpha":
        # Pair both normalization choices with their original score-fused versions.
        for v in current + extra:
            if v["fused"]:
                extra.append(_candidate(design, len(current) + len(extra), v["width"], v["stages"],
                                        True, v["reciprocal"], True, blocks=v["blocks"]))
    require(len(current) + len(extra) <= MAX_VARIANTS, "注意力候选数量超过搜索预算")
    return extra
