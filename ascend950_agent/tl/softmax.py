"""Emit stable row-wise Softmax, including exact-length unaligned GM transfers."""

from ..evaluator import require
from . import softmax_contract


def _simt(cols, span, threads):
    return f'''                with T.SimtVF(threads={threads}):
                    values = T.alloc_fragment(({span},), "float32")
                    top = T.alloc_fragment((1,), "float32")
                    numer = T.alloc_fragment(({span},), "float32")
                    total = T.alloc_fragment((1,), "float32")
                    for j in T.Parallel({span}, coalesced_width=T.int32(1)):
                        values[j] = T.if_then_else(j < {cols}, src[j], -T.infinity("float32"))
                    T.reduce_max(values, top, dim=0)
                    for j in T.Parallel({span}, coalesced_width=T.int32(1)):
                        numer[j] = T.exp(values[j] - top[0])
                    T.reduce_sum(numer, total, dim=0)
                    for j in T.Parallel({span}, coalesced_width=T.int32(1)):
                        dst[j] = numer[j] / total[0]'''


def _simd(cols, reciprocal=False):
    # Keep the input resident. Recompute exp in the final pass so there is
    # no UB store -> load dependency within the vector function.
    full, tail = divmod(cols, 64)
    maximum = accumulate = finish = ""
    if full:
        maximum = f'''
                    for j in T.serial({full}):
                        maximum = T.simd.vmax(maximum, T.simd.vld(src[j * 64]), mask)'''
        accumulate = f'''
                    for k in T.serial({full}):
                        diff = T.simd.vsub(T.simd.vld(src[k * 64]), top, mask)
                        total = T.simd.vadd(total, T.simd.vexp(diff, mask), mask)'''
        finish = f'''
                    for m in T.serial({full}):
                        offset = T.simd.vsub(T.simd.vld(src[m * 64]), top, mask)
                        numer = T.simd.vexp(offset, mask)
                        T.simd.vsts(dst[m * 64], T.simd.{'vmul' if reciprocal else 'vdiv'}(numer, factor, mask), mask)'''
    if tail:
        base = full * 64
        maximum += f'''
                    lanes = T.simd.vci(0, T.int32)
                    valid = T.simd.vcmps(lanes, T.int32({tail}), mask, op="lt")
                    last = T.simd.vsel(T.simd.vld(src[{base}]), low, valid)
                    maximum = T.simd.vmax(maximum, last, mask)'''
        accumulate += '''
                    last_exp = T.simd.vexp(T.simd.vsub(last, top, valid), valid)
                    total = T.simd.vadd(total, last_exp, mask)'''
        finish += f'''
                    T.simd.vsts(dst[{base}], T.simd.{'vmul' if reciprocal else 'vdiv'}(last_exp, factor, valid), valid)'''
    factor = "T.simd.vdupv(T.simd.vcadd(total, mask), mask)"
    if reciprocal:
        factor = f"T.simd.vdiv(T.simd.vdup(1.0, T.float32, mask), {factor}, mask)"
    return f'''                with T.SimdVF():
                    mask = T.simd.pset(32)
                    low = T.simd.vdup(T.float32(-3.4028234663852886e38), T.float32, mask)
                    maximum = T.simd.alloc_var(T.float32)
                    maximum = low{maximum}
                    top = T.simd.vdupv(T.simd.vcmax(maximum, mask), mask)
                    total = T.simd.alloc_var(T.float32)
                    total = T.simd.vdup(0.0, T.float32, mask){accumulate}
                    factor = {factor}{finish}'''


def _emit(v, rows, cols, span):
    blocks = v["blocks"]
    count = rows * cols
    steps = rows // blocks
    name = f"tl_softmax_v{v['id']}"
    loop = f"T.serial({steps})"
    versions = ""
    stages = v["stages"]
    if stages > 1:
        versions = f"            T.annotate_buffer_versions({{src: {stages}, dst: {stages}}})\n"
        loop = f"T.Pipelined({steps}, num_stages={stages})"
    body = (_simt(cols, span, v["threads"]) if v["mode"] == "SIMT"
            else _simd(cols, v.get("normalize") == "reciprocal"))
    return f'''import tilelang
import tilelang.ascend.language as T


def build():
    @T.prim_func
    def {name}(x: T.Tensor(({count},), "float32"),
                      y: T.Tensor(({count},), "float32")):
        with T.Kernel({blocks}) as bx:
            src = T.alloc_shared(({span},), "float32")
            dst = T.alloc_shared(({span},), "float32")
{versions}            for step in {loop}:
                base = (step * {blocks} + bx) * {cols}
                T.copy(x[base:base + {cols}], src[:{cols}])
{body}
                T.copy(dst[:{cols}], y[base:base + {cols}])

    return tilelang.compile({name})
'''


def _grids(rows, cores):
    """Prefer whole rows and keep multiple steps where the shape permits it."""
    choices = [b for b in range(1, min(rows, 1024) + 1) if rows % b == 0]
    first = min(choices, key=lambda b: (abs(b - cores), -b))
    grids = [first]
    for aim in (3 * cores, 2 * cores):
        rest = [b for b in choices if b not in grids and b >= min(cores, first) and rows // b >= 2]
        if rest:
            grids.append(min(rest, key=lambda b: abs(b - aim)))
    return grids


def _variants(rows, cols, budget, grids, offset=0, *, modes=("SIMT", "SIMD"),
              stages=(1, 2), normalize="divide"):
    span = max(128, 1 << (cols - 1).bit_length())
    variants = []
    for blocks in grids:
        for mode in modes:
            for depth in stages:
                cost = 2 * span * 4 * depth
                if cost > budget or rows // blocks < depth:
                    continue
                v = dict(id=offset + len(variants), mode=mode, blocks=blocks, tile=1,
                         stages=depth, threads=128 if mode == "SIMT" else 0,
                         normalize=normalize, ub_bytes=cost)
                v["source"] = _emit(v, rows, cols, span)
                variants.append(v)
    return variants


def design(plan):
    shape = softmax_contract.match(plan)
    if shape is None:
        return None
    rows, cols = shape
    target = plan["spec"]["target"]
    cores, budget = target.get("aiv"), target.get("ub_budget_bytes")
    require(type(cores) is int and 1 <= cores <= 1024 and type(budget) is int and budget > 0,
            "需要有效的 AIV 数与 UB 预算")
    variants = _variants(rows, cols, budget, _grids(rows, cores)[:2])
    require(variants, "UB 预算无法容纳填充后的一行输入与输出")
    return dict(kind="softmax", rows=rows, cols=cols, size=rows * cols,
                inputs=[rows * cols], variants=variants)


def refine(design, profile):
    """Add one family of trials, chosen only from the measured baseline."""
    hint = profile.get("experiment") or {}
    direction = hint.get("direction")
    if profile.get("issue") or not hint.get("basis"):
        return []
    rows, cols, target = design["rows"], design["cols"], design["target"]
    grids = _grids(rows, target["aiv"])
    args = (rows, cols, target["ub_budget_bytes"])
    start = len(design["variants"])
    if direction == "tiling":
        return _variants(*args, grids[2:], start)
    if direction == "pipeline":
        return _variants(*args, grids[:2], start, stages=(3,))
    if direction == "algorithm":
        return _variants(*args, grids[:2], start, modes=("SIMD",), normalize="reciprocal")
    return []


def follow_up(design, profile, winner):
    """Keep matched controls when a small timing shift changes the top signal."""
    hint = profile.get("experiment") or {}
    if profile.get("issue") or not hint.get("basis") or winner == 0:
        return []
    rows, cols, target = design["rows"], design["cols"], design["target"]
    old = design["variants"]
    v = old[winner]
    direction = hint.get("direction")
    if direction == "algorithm":
        options = [(v["blocks"], "SIMD", "reciprocal", v["stages"])]
    elif direction in ("tiling", "pipeline"):
        if direction == "pipeline" and v["stages"] == 3:
            return []
        # Tiling and transfer overlap interact. Vary both with the same controls
        # on either side of the profiler's heuristic for tail imbalance.
        modes = ["divide", "reciprocal"] if v["normalize"] == "reciprocal" else ["divide"]
        options = [(grid, v["mode"], norm, depth)
                   for grid in _grids(rows, target["aiv"])
                   for norm in modes for depth in sorted({v["stages"], 2, 3})]
    else:
        return []
    used = {(a["blocks"], a["mode"], a["normalize"], a["stages"]) for a in old}
    extra = []
    for grid, mode, norm, depth in options:
        if (grid, mode, norm, depth) not in used:
            extra += _variants(rows, cols, target["ub_budget_bytes"], [grid], len(old) + len(extra),
                               modes=(mode,), stages=(depth,), normalize=norm)
    require(len(old) + len(extra) <= 24, "Softmax 搜索超出候选预算")
    return extra
