"""Emit a typed, fused TileLang expression. No identifiers or calls from user code."""
import math

from ..evaluator import require


OPS = {"add", "mul", "sub", "square", "neg", "sinh", "exp", "sqrt"}


def _expression(node, vector):
    op = node["op"]
    args = list(node["args"])
    if op == "const":
        value = f"T.float32({float(node['attrs']['value'])!r})"
        return f'T.simd.vdup({value}, T.float32, mask)' if vector else value
    if op == "square":
        op, args = "mul", args * 2
    x = args[0]
    if op == "sinh":
        if vector:
            return (f"T.simd.vmuls(T.simd.vsub(T.simd.vexp({x}, mask), "
                    f"T.simd.vexp(T.simd.vneg({x}, mask), mask), mask), T.float32(0.5), mask)")
        return f"(T.exp({x}) - T.exp(-{x})) * T.float32(0.5)"
    if vector:
        return f"T.simd.v{op}({', '.join(args)}, mask)"
    if op in {"neg", "exp", "sqrt"}:
        return f"-{x}" if op == "neg" else f"T.{op}({x})"
    symbol = {"add": "+", "mul": "*", "sub": "-"}[op]
    return f"{x} {symbol} {args[1]}"


def _emit(graph, size, v):
    tile, stages, blocks = v["tile"], v["stages"], v["blocks"]
    steps = size // (tile * blocks)
    symbol = f"tl_fused_v{v['id']}"
    vector = v["mode"] == "SIMD"
    args = [n["id"] for n in graph["nodes"] if n["op"] == "input"]
    buffers = [f"ub_{k}" for k in args] + ["out_ub"]
    signature = ", ".join(f'{k if k == "y" else "x_" + k}: T.Tensor(({size},), "float32")' for k in [*args, "y"])
    lines = ["import tilelang", "import tilelang.ascend.language as T", "", "", "def build():",
             "    @T.prim_func", f"    def {symbol}({signature}):", f"        with T.Kernel({blocks}) as bx:"]
    for name in buffers:
        lines.append(f'            {name} = T.alloc_shared(({tile},), "float32")')
    loop = f"T.serial({steps})"
    if stages > 1:
        versions = ", ".join(f"{key}: {stages}" for key in buffers)
        lines.append("            T.annotate_buffer_versions({" + versions + "})")
        loop = f"T.Pipelined({steps}, num_stages={stages})"
    lines.extend([f"            for t in {loop}:", f"                base = (t * {blocks} + bx) * {tile}"])
    for k in args:
        lines.append(f"                T.copy(x_{k}[base:base + {tile}], ub_{k})")
    if vector:
        lines.extend(["                with T.SimdVF():", "                    mask = T.simd.pset(32)",
                      f"                    for i in T.serial({tile // 64}):"])
    else:
        lines.extend([f"                with T.SimtVF(threads={v['threads']}):",
                      f"                    for i in T.Parallel({tile}):"])
    for n in graph["nodes"]:
        k = n["id"]
        if n["op"] == "input":
            value = f"T.simd.vld(ub_{k}[i * 64])" if vector else f"ub_{k}[i]"
        else:
            value = _expression(n, vector)
        lines.append(f"                        {k} = {value}")
    result = graph["outputs"][0]
    out = f"T.simd.vsts(out_ub[i * 64], {result}, mask)" if vector else f"out_ub[i] = {result}"
    lines.extend([f"                        {out}", f"                T.copy(out_ub, y[base:base + {tile}])",
                  "", f"    return tilelang.compile({symbol})", ""])
    return "\n".join(lines)


def design(plan):
    graph, target = plan["graph"], plan["spec"]["target"]
    nodes = graph["nodes"]
    inputs = [n for n in nodes if n["op"] == "input"]
    require(len(plan["spec"]["inputs"]) == len(inputs), "不能删除未使用的接口输入")
    require(1 <= len(inputs) <= 4 and len(graph["outputs"]) == 1 and
            1 <= len([n for n in nodes if n["op"] in OPS]) <= 12, "逐元素需要 1 至 4 个输入、单输出和 1 至 12 步运算")
    shape = inputs[0]["shape"]
    for n in nodes:
        require(n["op"] in OPS | {"input", "const"}, f"尚无对应 TileLang 模板，节点 {n['op']}")
        require(n["op"] == "const" or (n["shape"] == shape and n["dtype"] == "fp32"),
                "当前逐元素只支持同形连续 FP32，可含标量常数")
    size = math.prod(shape)
    require(size <= 2**24 and size % 64 == 0, "逐元素总数须为 64 的倍数且不超过 2²⁴，不能舍弃尾块")
    cores, budget = target.get("aiv"), target.get("ub_budget_bytes")
    require(cores and cores <= 1024 and budget, "需要有效的 AIV 数与 UB 可用预算")
    width = (len(inputs) + 1) * 4
    # Prefer a few waves of uniform logical blocks. Every iteration covers one complete tile.
    options = [b for b in range(1, min(cores * 8, 1024, size // 64) + 1) if size % (64 * b) == 0]
    blocks = min(options, key=lambda b: ((size // b) % 1024 != 0, size // b < 2048,
                                         b < cores // 2, abs(b - cores), b))
    if blocks < min(cores, size // 64) / 2:
        blocks = min(options, key=lambda b: (abs(b - cores), b))
    span = size // blocks
    tiles = [t for t in (4096, 2048, 1024, 512, 256, 128, 64)
             if span % t == 0 and width * t <= budget]
    require(tiles, "UB 空间不足以容纳单个向量及输出")
    first = next((t for t in tiles if t * 2 <= span and width * t * 2 <= budget), tiles[0])
    variants = []
    for tile in [first] + [t for t in tiles if t < first][:1]:
        for mode in ("SIMD", "SIMT"):
            for stages in (1, 2):
                if tile * stages > span or width * tile * stages > budget:
                    continue
                item = dict(id=len(variants), blocks=blocks, mode=mode, tile=tile, stages=stages,
                            ub_bytes=width * tile * stages, threads=min(256, tile) if mode == "SIMT" else 0)
                item["source"] = _emit(graph, size, item)
                variants.append(item)
    return dict(kind="pointwise", size=size, inputs=[size] * len(inputs), variants=variants, graph=graph)


def oracle(design, seed):
    import numpy as np

    table = dict(add=np.add, mul=np.multiply, sub=np.subtract, neg=np.negative, sinh=np.sinh,
                 square=np.square, exp=np.exp, sqrt=np.sqrt)
    graph, size = design["graph"], design["size"]
    rng = np.random.default_rng(seed)
    arrays, values = [], {}
    nonnegative = any(n["op"] == "sqrt" for n in graph["nodes"])
    for n in graph["nodes"]:
        if n["op"] == "input":
            x = rng.uniform(0 if nonnegative else -0.75, 0.75, size).astype(np.float32)
            x[:4] = np.roll([0., 0.25 if nonnegative else -0.25, 0.5, 1e-7], len(arrays))
            arrays.append(x)
            val = x
        elif n["op"] == "const":
            val = np.float32(n["attrs"]["value"])
        elif n["op"] in ("sinh", "exp", "sqrt"):
            # Round once to FP32 after the higher precision library call.
            val = table[n["op"]](values[n["args"][0]], dtype=np.float64).astype(np.float32)
        else:
            val = table[n["op"]](*(values[k] for k in n["args"]))
        values[n["id"]] = val
    expected = values[graph["outputs"][0]]
    require(expected.shape == (size,) and np.isfinite(expected).all(), "Golden 非有限或形状不符，请核对定义域")
    return arrays, expected
