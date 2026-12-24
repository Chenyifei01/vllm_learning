"""Match and lower a row-wise FP32 RMSNorm graph to TileLang Ascend."""

from ..evaluator import require


def _match(graph):
    """Match argument order and data dependencies, independent of variable names."""
    order = graph["nodes"]
    if len(order) != 9 or len(graph["outputs"]) != 1:
        return None
    x, weight = order[:2]
    if x["op"] != "input" or weight["op"] != "input":
        return None
    nodes = {n["id"]: n for n in order}
    out = nodes[graph["outputs"][0]]
    if out["op"] != "mul" or out["args"][1] != weight["id"]:
        return None
    scaled = nodes[out["args"][0]]
    if scaled["op"] != "mul" or scaled["args"][0] != x["id"]:
        return None
    inv = nodes[scaled["args"][1]]
    if inv["op"] != "rsqrt":
        return None
    shift = nodes[inv["args"][0]]
    if shift["op"] != "add":
        return None
    avg, eps = (nodes[k] for k in shift["args"])
    if eps["op"] != "const" or avg["op"] != "mean" or avg["attrs"] != {"axes": [1], "keepdim": True}:
        return None
    square = nodes[avg["args"][0]]
    if not ((square["op"] == "mul" and square["args"] == [x["id"], x["id"]])
            or (square["op"] == "square" and square["args"] == [x["id"]])):
        return None
    if len(x["shape"]) != 2 or weight["shape"] != x["shape"][1:]:
        return None
    if any(node["shape"] != x["shape"] for node in (square, scaled, out)):
        return None
    if eps["shape"] or any(node["shape"] != [x["shape"][0], 1] for node in (avg, shift, inv)):
        return None
    return x["shape"], eps["attrs"]["value"]


def _simd(tile, cols, eps):
    return f'''                with T.SimdVF():
                    mask = T.simd.pset(32)
                    for row in T.serial({tile}):
                        total = T.simd.alloc_var(T.float32)
                        total = T.simd.vdup(0.0, T.float32, mask)
                        for j in T.serial({cols // 64}):
                            x_vec = T.simd.vld(src[row * {cols} + j * 64])
                            total = T.simd.vadd(total, T.simd.vmul(x_vec, x_vec, mask), mask)
                        reduced = T.simd.vdupv(T.simd.vcadd(total, mask), mask)
                        mean = T.simd.vmuls(reduced, T.float32({1 / cols!r}), mask)
                        norm = T.simd.vsqrt(T.simd.vadds(mean, T.float32({eps!r}), mask), mask)
                        reciprocal = T.simd.vdiv(T.simd.vdup(1.0, T.float32, mask), norm, mask)
                        for k in T.serial({cols // 64}):
                            values = T.simd.vld(src[row * {cols} + k * 64])
                            gamma = T.simd.vld(weights[k * 64])
                            scaled = T.simd.vmul(values, reciprocal, mask)
                            T.simd.vsts(dst[row * {cols} + k * 64], T.simd.vmul(scaled, gamma, mask), mask)'''


def _emit(v, rows, cols, eps):
    blocks, tile = v["blocks"], v["tile"]
    count, span = rows * cols, tile * cols
    steps = rows // (blocks * tile)
    name = f"tl_rms_v{v['id']}"
    loop = f"T.serial({steps})"
    versions = ""
    if v["stages"] == 2:
        versions = "            T.annotate_buffer_versions({src: 2, dst: 2})\n"
        loop = f"T.Pipelined({steps}, num_stages=2)"
    return f'''import tilelang
import tilelang.ascend.language as T


def build():
    @T.prim_func
    def {name}(x: T.Tensor(({count},), "float32"),
                  w: T.Tensor(({cols},), "float32"),
                  y: T.Tensor(({count},), "float32")):
        with T.Kernel({blocks}) as bx:
            weights = T.alloc_shared(({cols},), "float32")
            src = T.alloc_shared(({span},), "float32")
            dst = T.alloc_shared(({span},), "float32")
{versions}            T.copy(w[:{cols}], weights[:{cols}])
            for step in {loop}:
                base = (step * {blocks} + bx) * {span}
                T.copy(x[base:base + {span}], src)
{_simd(tile, cols, eps) if v["mode"] == "SIMD" else _simt(tile, cols, eps, v["threads"])}
                T.copy(dst, y[base:base + {span}])

    return tilelang.compile({name})
'''


def _simt(tile, cols, eps, threads):
    return f'''                with T.SimtVF(threads={threads}):
                    values = T.alloc_fragment(({tile}, {cols}), "float32")
                    for r, j in T.Parallel({tile}, {cols}, coalesced_width=T.int32(1)):
                        values[r, j] = src[r * {cols} + j]
                    squares = T.alloc_reducer(({tile},), "float32", op="sum")
                    T.reducer_init(squares)
                    for r, j in T.Parallel({tile}, {cols}, coalesced_width=T.int32(1)):
                        T.reducer_update(squares[r], values[r, j] * values[r, j])
                    scale = T.alloc_fragment(({tile},), "float32")
                    T.finalize_reducer(squares, scale)
                    for r in T.Parallel({tile}):
                        scale[r] = T.rsqrt(scale[r] / {cols} + T.float32({eps!r}))
                    for r, j in T.Parallel({tile}, {cols}, coalesced_width=T.int32(1)):
                        dst[r * {cols} + j] = values[r, j] * scale[r] * weights[j]'''


def design(plan, *, include_simd=False):
    """Compare tiles and stages on up to two exact whole-row grids."""
    matched = _match(plan["graph"])
    if matched is None:
        return None
    (rows, cols), eps = matched
    require(len(plan["spec"]["inputs"]) == 2, "RMSNorm 需要恰好两个输入")
    require(all(t["dtype"] == "fp32" for t in plan["graph"]["tensors"]), "RMSNorm 仅支持 FP32")
    require(128 <= cols <= 4096 and cols & (cols - 1) == 0, "行宽须为 128 到 4096 的 2 次幂")
    require(rows * cols <= 2**24, "RMSNorm 最多验证 2²⁴ 个元素")
    require(type(eps) in (int, float) and 2**-126 <= eps <= (2 - 2**-23) * 2**127,
            "epsilon 必须为正的 FP32 正规数")
    target = plan["spec"]["target"]
    cores, budget = target.get("aiv"), target.get("ub_budget_bytes")
    require(type(cores) is int and 1 <= cores <= 1024 and type(budget) is int and budget > 0,
            "需要有效的 AIV 数与 UB 预算")
    primary = next(b for b in range(min(cores, rows), 0, -1) if rows % b == 0)
    configs = []
    for tile in (1, 2):
        if rows % (primary * tile):
            continue
        for stages in (1, 2):
            # One resident weight vector, plus distinct input and output queues.
            ub_bytes = 4 * cols * (1 + 2 * tile * stages)
            if ub_bytes <= budget and rows // (primary * tile) >= stages:
                configs.append((tile, stages, ub_bytes))
    require(configs, "UB 预算无法容纳一行输入、输出和常驻 gamma")

    # For the second grid, retain every primary configuration and at least
    # two iterations per logical block, even for the widest row tile.
    grids = [primary]
    widest = max(tile for tile, _, _ in configs)
    options = [b for b in range(cores + 1, min(1024, rows // (2 * widest)) + 1)
               if rows % (b * widest) == 0]
    if options:
        grids.append(min(options, key=lambda b: abs(b - 4 * cores)))
    variants = []
    for blocks in grids:
        for tile, stages, ub_bytes in configs:
            v = dict(id=len(variants), mode="SIMT", blocks=blocks, tile=tile,
                     stages=stages, threads=128, ub_bytes=ub_bytes)
            v["source"] = _emit(v, rows, cols, float(eps))
            variants.append(v)
    if include_simd:
        for original in variants.copy():
            v = dict(original, id=len(variants), mode="SIMD", threads=0)
            v["source"] = _emit(v, rows, cols, float(eps))
            variants.append(v)
    return dict(kind="rmsnorm", rows=rows, cols=cols, eps=float(eps), size=rows * cols,
                inputs=[rows * cols, cols], variants=variants)


def oracle(design, seed):
    """Seeded dense values, zero and near-zero rows, and a sparse high-range row."""
    import numpy as np

    rows, cols = design["rows"], design["cols"]
    rng = np.random.default_rng(seed)
    gamma = rng.uniform(-2, 2, cols).astype(np.float32)
    # Exact binary fractions avoid CPU-specific tails of normal samplers.
    x = rng.integers(-32768, 32768, (rows, cols), dtype=np.int32).astype(np.float32)
    x *= 2.0**-14
    if rows > 1:
        x[1].fill(0)
    if rows > 2:
        x[2] *= 2.0**-27
    if rows > 3:
        x[3].fill(0)
        x[3, [0, -1]] = [100, -1000]
    expected = np.empty_like(x)
    for start in range(0, rows, 64):
        batch = x[start:start + 64].astype(np.float64)
        norm = np.sqrt(np.mean(batch * batch, axis=1, keepdims=True) + design["eps"])
        expected[start:start + 64] = (batch / norm) * gamma
    return [x.ravel(), gamma], expected.ravel()
