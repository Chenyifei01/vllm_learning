"""Recognize FP16 inputs to FP32 MatMul + ReLU and build exact host references."""

from ..evaluator import require


def _valid_dims(m, k, n, rectify):
    return (all(type(d) is int and d > 0 for d in (m, k, n))
            and type(rectify) is bool and (not rectify or k == 128)
            and m % 64 == n % 64 == 0 and k % 16 == 0 and k <= 256
            and max(m * k, k * n, m * n) <= 2**24 and m * k * n <= 2**30)


def match(plan):
    """Preserve function argument order, even for square matrices and named temporaries."""
    graph, spec = plan["graph"], plan["spec"]
    nodes, inputs, target = graph["nodes"], spec["inputs"], spec["target"]
    ops = [node["op"] for node in nodes]
    if (len(nodes) not in (6, 7) or ops[:2] != ["input", "input"]
            or ops[-2:] != ["matmul", "relu"]):
        return None
    x, w, *transforms, product, out = nodes
    if len(inputs) != 2 or len({node["id"] for node in nodes}) != len(nodes) or len(product["args"]) != 2:
        return None
    if (len(x["shape"]) != 2 or len(w["shape"]) != 2 or x["shape"][1] != w["shape"][0]
            or x["attrs"]["name"] == w["attrs"]["name"]):
        return None
    m, k = x["shape"]
    n = w["shape"][1]
    aic, aiv = target.get("aic"), target.get("aiv")
    rectify = len(transforms) == 3
    if (not _valid_dims(m, k, n, rectify) or type(aic) is not int or aic <= 0
            or type(aiv) is not int or aiv != 2 * aic):
        return None
    left = x
    if rectify:
        left = next((node for node in transforms if node["op"] == "relu"), None)
        if (not left or left["args"] != [x["id"]] or left["shape"] != x["shape"]
                or left["dtype"] != "fp16" or left["attrs"]):
            return None
    # Casting w first is legal. Swapping the operands of the product is not.
    casts = {node["id"]: node for node in transforms if node["op"] == "cast"}
    for source, operand, key in zip((x, w), (left, w), product["args"]):
        cast = casts.get(key)
        if (source["args"] or source["dtype"] != "fp16"
                or inputs.get(source["attrs"]["name"]) != dict(shape=source["shape"], dtype="fp16")
                or not cast or cast["args"] != [operand["id"]] or cast["shape"] != source["shape"]
                or cast["dtype"] != "fp32" or cast["attrs"]):
            return None
    if (any(node["dtype"] != "fp32" or node["attrs"] or node["shape"] != [m, n] for node in (product, out))
            or out["args"] != [product["id"]] or graph["outputs"] != [out["id"]]):
        return None
    return m, k, n


def pre_relu(plan):
    """Only the validated three-transform graph rectifies x before its FP32 cast."""
    return len(plan["graph"]["nodes"]) == 7 and match(plan) is not None


def oracle(design, seed):
    """Use binary fractions whose dot products are exact under any FP32 reduction order."""
    import numpy as np

    m, k, n = design["m"], design["k"], design["n"]
    rectify = design.get("pre_relu", False)
    require(_valid_dims(m, k, n, rectify) and design.get("size", m * n) == m * n
            and design.get("inputs", [m * k, k * n]) == [m * k, k * n], "MatMul + ReLU 形状或长度不符")
    rng = np.random.default_rng(seed)
    x = rng.integers(-64, 65, (m, k), dtype=np.int16).astype(np.float16)
    w = rng.integers(-64, 65, (k, n), dtype=np.int16).astype(np.float16)
    # Force zeros, both extrema, exact cancellation and one last-lane contribution.
    x[0], x[1], x[2] = 0, 64, -64
    x[3, ::2], x[3, 1::2] = 64, -64
    w[:, :4] = x[:4].T
    x[-1] = 0
    w[:, -1] = 0
    x[-1, -1] = w[-1, -1] = 1
    # Every partial sum has numerator at most 256 * 64**2 = 2**20 over 2**14.
    x *= 2.0**-7
    w *= 2.0**-7
    y = np.empty((m, n), dtype=np.float32)
    left = np.maximum(x, 0) if rectify else x
    np.matmul(left, w, dtype=np.float64, out=y)
    np.maximum(y, 0.0, out=y)
    return [x.ravel(), w.ravel()], y.ravel()
