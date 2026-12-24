"""Recognize single-head FP16 attention and compute a reproducible FP64 reference."""

from functools import lru_cache

from ..evaluator import require


def _valid(m, n, scale):
    # The two binary64 evaluations of 1/sqrt(128) differ by one ULP.
    return (type(m) is int and type(n) is int and 0 < m <= 16384 and 0 < n <= 4096
            and m % 128 == n % 128 == 0 and m * n <= 2**24
            and type(scale) is float and scale in (0.08838834764831845, 0.08838834764831843, 0.125))


def match(plan):
    """Check Q, K, V in argument order, regardless of the order of local casts."""
    graph, spec = plan["graph"], plan["spec"]
    nodes, inputs, target = graph["nodes"], spec["inputs"], spec["target"]
    aic, aiv = target.get("aic"), target.get("aiv")
    if (len(inputs) != 3 or len(nodes) != 12 or len({x["id"] for x in nodes}) != len(nodes)
            or type(aic) is not int or aic <= 0 or type(aiv) is not int or aiv != 2 * aic):
        return None
    q, k, v = nodes[:3]
    if any(x["op"] != "input" or x["args"] or len(x["shape"]) != 2 for x in (q, k, v)):
        return None
    m, n = q["shape"][0], k["shape"][0]
    scale = next((x["attrs"].get("value") for x in nodes if x["op"] == "const"), None)
    if not _valid(m, n, scale):
        return None

    def find(op, args, shape, dtype="fp32", **attrs):
        return next((x["id"] for x in nodes if x["op"] == op and x["args"] == args
                     and x["shape"] == shape and x["dtype"] == dtype and x["attrs"] == attrs), None)

    tensors, casts = [], []
    for x, rows in zip((q, k, v), (m, n, n)):
        name = x["attrs"].get("name")
        shape = [rows, 128]
        if (inputs.get(name) != dict(shape=shape, dtype="fp16")
                or find("input", [], shape, "fp16", name=name) != x["id"]):
            return None
        tensors.append(dict(name=name, io="read", shape=shape, dtype="fp16"))
        casts.append(find("cast", [x["id"]], shape))
    qt, kt, vt = casts
    key = find("transpose", [kt], [128, n], axes=[0, 1])
    scores = find("matmul", [qt, key], [m, n])
    factor = find("const", [], [], "scalar", value=scale)
    scaled = find("mul", [scores, factor], [m, n])
    prob = find("softmax", [scaled], [m, n], axes=[1])
    out = find("matmul", [prob, vt], [m, 128])
    tensors.append(dict(name="out0", io="write", shape=[m, 128], dtype="fp32"))
    if (None in (*casts, key, scores, factor, scaled, prob, out)
            or graph["outputs"] != [out] or graph["tensors"] != tensors):
        return None
    return m, n, scale


@lru_cache(maxsize=3)
def _exp_table(scale):
    """Tabulate all possible shifted logits without depending on the host libm."""
    from decimal import Context, Decimal, localcontext

    import numpy as np

    # Q and K are eighths. Dot products in units of 1/64 lie in [-2048, 2048].
    with localcontext(Context(prec=40)):
        delta = -Decimal.from_float(scale) / 64
        weights = np.array([float((i * delta).exp()) for i in range(4097)])
    # exp(-8) <= w <= 1. Splitting at bit 32 gives two dyadic parts with
    # <=33-bit numerators. Even after multiplying by V and summing 4096
    # terms, each partial sum is exact in FP64 for any BLAS reduction order.
    high = np.rint(weights * 2**32) * 2.0**-32
    return high, weights - high


def oracle(design, seed):
    """Bound score storage by chunking query rows, independent of kernel tiling."""
    import numpy as np

    m, n, scale = design.get("m"), design.get("n"), design.get("scale")
    require(_valid(m, n, scale), "FlashAttention 形状或缩放常量不符")
    sizes = [m * 128, n * 128, n * 128]
    inputs, size = design.get("inputs", sizes), design.get("size", sizes[0])
    require(type(size) is int and size == sizes[0] and isinstance(inputs, list)
            and inputs == sizes and all(type(x) is int for x in inputs), "FlashAttention 输入输出长度不符")
    require(type(seed) is int and 0 <= seed < 2**32, "FlashAttention 数据集需要无符号 32 位整数种子")
    rng = np.random.default_rng(seed)
    q = rng.integers(-4, 5, (m, 128), dtype=np.int16).astype(np.float16)
    k = rng.integers(-2, 3, (n, 128), dtype=np.int16).astype(np.float16)
    v = rng.integers(-4, 5, (n, 128), dtype=np.int16).astype(np.float16)
    # The first query sees a new maximum at the end of every KV block.
    # The second is uniform. The third has tied maxima in the first and last blocks.
    q[0], q[1], q[2] = 4, 0, -4
    for end in range(128, n + 1, 128):
        k[end - 1] = 2
        k[end - 1, :128 * end // n] = 4
    k[0] = k[-2] = -4
    v[0], v[-1] = -4, 4
    v *= 0.125

    high, low = _exp_table(scale)
    keys, values = k.T.astype(np.float64), v.astype(np.float64)
    result = np.empty((m, 128), dtype=np.float32)
    step = (1 << 18) // n
    for start in range(0, m, step):
        ix = slice(start, start + step)
        scores = q[ix].astype(np.float64) @ keys
        indices = (scores.max(axis=1, keepdims=True) - scores).astype(np.int32)
        hi, lo = high[indices], low[indices]
        mass = hi.sum(axis=1, keepdims=True) + lo.sum(axis=1, keepdims=True)
        result[ix] = (hi @ values + lo @ values) / mass
    q *= 0.125
    k *= 0.125
    return [q.ravel(), k.ravel(), v.ravel()], result.ravel()
