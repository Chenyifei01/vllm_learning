"""Recognize stable row Softmax and validate its probability distributions."""

import sys

from ..evaluator import require


ROW_ATOL = 1e-5


def _valid_shape(shape):
    return (isinstance(shape, (tuple, list)) and len(shape) == 2
            and all(type(d) is int and d > 0 for d in shape)
            and shape[1] <= 8192 and shape[0] * shape[1] <= 2**24)


def match(plan):
    """Only match the original input and a reduction over its complete last axis."""
    graph, inputs = plan["graph"], plan["spec"]["inputs"]
    nodes = graph["nodes"]
    if len(inputs) != 1 or len(nodes) not in (2, 6) or len(graph["outputs"]) != 1:
        return None
    x, out = nodes[0], nodes[-1]
    shape = x["shape"]
    if (x["op"] != "input" or x["args"] or not _valid_shape(shape)
            or inputs.get(x["attrs"].get("name")) != dict(shape=shape, dtype="fp32")
            or any(n["dtype"] != "fp32" for n in nodes)
            or graph["outputs"] != [out["id"]] or out["shape"] != shape):
        return None
    if len(nodes) == 2:
        if out["op"] != "softmax" or out["args"] != [x["id"]] or out["attrs"] != {"axes": [1]}:
            return None
    else:
        _, top, shifted, exp, total, _ = nodes
        if (top["op"] != "amax" or top["args"] != [x["id"]]
                or shifted["op"] != "sub" or shifted["args"] != [x["id"], top["id"]]
                or exp["op"] != "exp" or exp["args"] != [shifted["id"]]
                or total["op"] != "sum" or total["args"] != [exp["id"]]
                or out["op"] != "div" or out["args"] != [exp["id"], total["id"]]):
            return None
        if any(n["shape"] != [shape[0], 1] or n["attrs"] != {"axes": [1], "keepdim": True}
               for n in (top, total)):
            return None
        if shifted["shape"] != shape or exp["shape"] != shape:
            return None
    return tuple(shape)


def _chunks(rows, cols):
    step = (1 << 18) // cols
    for start in range(0, rows, step):
        yield slice(start, min(start + step, rows))


def oracle(design, seed):
    """Seeded binary fractions and adversarial rows, with a bounded FP64 working set."""
    import numpy as np

    rows, cols = design["rows"], design["cols"]
    require(_valid_shape((rows, cols)) and rows * cols == design["size"], "Softmax 输入形状不符")
    rng = np.random.default_rng(seed)
    x = np.empty((rows, cols), dtype=np.float32)
    for ix in _chunks(rows, cols):
        x[ix] = rng.integers(-8192, 8193, x[ix].shape, dtype=np.int32)
    x *= 2.0**-10
    # All-negative values detect zero-padded maxima and extra denominator lanes.
    x[0] -= 128
    if cols > 1:
        x[0, -1] = -119
    if rows > 1:
        x[1].fill(-3.5)
    if rows > 2:
        x[2].fill(-1024)
        x[2, -1] = 1024
    if rows > 3:
        x[3].fill(-1024)
        x[3, [0, -1]] = 1024
    if rows > 4:
        x[4] *= 2.0**-14
    expected = np.empty_like(x)
    with np.errstate(under="ignore"):
        for ix in _chunks(rows, cols):
            batch = x[ix].astype(np.float64)
            batch -= batch.max(axis=1, keepdims=True)
            np.exp(batch, out=batch)
            expected[ix] = batch / batch.sum(axis=1, keepdims=True)
    return [x.ravel()], expected.ravel()


def properties(actual, shape):
    """Check range and row mass separately from the elementwise comparison."""
    import numpy as np

    require(_valid_shape(shape), "Softmax 输出必须是支持的二维形状")
    rows, cols = shape
    require(isinstance(actual, np.ndarray) and actual.dtype.kind == "f" and actual.flags.c_contiguous
            and actual.shape in ((rows * cols,), (rows, cols)), "Softmax 输出布局或长度不符")
    values = actual.reshape(rows, cols)
    invalid, maximum = 0, 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        for ix in _chunks(rows, cols):
            block = values[ix]
            valid = ((block >= 0) & (block <= 1)).all(axis=1)
            error = np.abs(block.sum(axis=1, dtype=np.float64) - 1)
            invalid += int(np.count_nonzero(~valid | ~(error <= ROW_ATOL)))
            if not np.isfinite(error).all():
                maximum = None
            elif maximum is not None:
                maximum = max(maximum, float(error.max()))
    return dict(passed=invalid == 0, max_row_error=maximum, invalid_rows=invalid)


def validate_row_check(record, rows, *, passed=True):
    """Check saved row evidence even when the elementwise comparison failed."""
    require(type(rows) is int and 1 <= rows <= 2**24 and type(passed) is bool,
            "Softmax 行数或精度状态无效")
    require(isinstance(record, dict) and set(record) == {"passed", "invalid_rows", "max_row_error"},
            "Softmax 概率检查字段不符")
    invalid, error = record["invalid_rows"], record["max_row_error"]
    require(type(invalid) is int and 0 <= invalid <= rows and record["passed"] is (invalid == 0),
            "Softmax 概率检查状态与异常行数不符")
    # An out-of-range pair such as (-0.5, 1.5) still sums to one.
    require(error is None or (type(error) in (int, float) and 0 <= error <= sys.float_info.max),
            "Softmax 最大行和误差无效")
    if invalid == 0:
        require(error is not None and error <= ROW_ATOL, "Softmax 最大行和误差超限或缺失")
    else:
        require(not passed, "Softmax 概率检查未通过")
