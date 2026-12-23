"""Independent FP64 oracle and frozen FP32 acceptance rule for RMSNorm."""

import math

import numpy as np


COLS = 4096
MAX_ROWS = 8192
EPSILON = 1e-6
ATOL = 2e-6
RTOL = 1e-5
_CHUNK = 64
_EXAMPLES = 5


def _check_rows(rows):
    if type(rows) is not int or not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"rows must be an integer in [1, {MAX_ROWS}]")


def contract(rows: int) -> dict:
    """Count unique logical elements once, independently of per-core reuse."""
    _check_rows(rows)
    n = rows * COLS
    return {
        "operator": "RMSNorm", "formula": "y = x * rsqrt(mean(x*x, axis=-1, keepdims=True) + epsilon) * gamma",
        "epsilon": EPSILON, "rows": rows, "cols": COLS, "shape": f"{rows}x{COLS}",
        "dtype": "fp32", "layout": "ND", "contiguous": True,
        "tensors": [
            {"name": "x", "io": "read", "shape": [rows, COLS], "dtype": "fp32"},
            {"name": "gamma", "io": "read", "shape": [COLS], "dtype": "fp32"},
            {"name": "y", "io": "write", "shape": [rows, COLS], "dtype": "fp32"},
        ],
        "read_bytes": 4 * (n + COLS), "write_bytes": 4 * n, "logical_bytes": 4 * (2 * n + COLS),
        "work": {
            "square": n, "sum_add": n - rows, "mean_scale": rows, "epsilon_add": rows,
            "rsqrt": rows, "normalize_mul": n, "gamma_mul": n,
            "note": "按公式计数。gamma 广播只计一次逻辑读取。实际指令数、各核重复读取和主存流量需另行核实。",
        },
        "tolerance": {"atol": ATOL, "rtol": RTOL, "rule": "finite and abs(actual-expected) <= atol + rtol*abs(expected)"},
    }


def generate(rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic dense input with edge rows when space permits."""
    _check_rows(rows)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.Generator(np.random.PCG64(seed))
    gamma = rng.uniform(-2, 2, COLS).astype(np.float32)
    x = rng.standard_normal((rows, COLS), dtype=np.float32)
    # Keep row 0 random even in the smallest case.
    if rows > 1:
        x[1].fill(0)
    if rows > 2:
        x[2] *= 1e-8
    if rows > 3:
        x[3].fill(0)
        x[3, [0, -1]] = [100, -1000]
    if rows > 4:
        x[4, ::2], x[4, 1::2] = 1, -1
    if rows > 5:
        x[5] *= math.sqrt(EPSILON)
    return x, gamma


def golden(x: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """Compute in FP64 to avoid reproducing the kernel's FP32 reduction order."""
    if not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[1] != COLS:
        raise ValueError(f"x must have shape [rows, {COLS}]")
    _check_rows(x.shape[0])
    if not isinstance(gamma, np.ndarray) or gamma.shape != (COLS,):
        raise ValueError(f"gamma must have shape [{COLS}]")
    if any(t.dtype != np.float32 or not t.flags.c_contiguous for t in (x, gamma)):
        raise ValueError("x and gamma must be contiguous FP32 arrays")
    if not np.isfinite(gamma).all():
        raise ValueError("gamma must be finite")

    y = np.empty(x.shape, dtype=np.float64)
    for start in range(0, len(x), _CHUNK):
        block = y[start:start + _CHUNK]
        block[:] = x[start:start + _CHUNK]
        if not np.isfinite(block).all():
            raise ValueError("x must be finite")
        block /= np.sqrt(np.mean(np.square(block), axis=1, keepdims=True) + EPSILON)
        block *= gamma
    return y


def compare(actual: np.ndarray, expected: np.ndarray) -> dict:
    """Check every element. Invalid layouts have no elementwise error statistics."""
    result = {
        "passed": False, "checked": 0, "mismatches": None, "nonfinite": 0,
        "max_abs": None, "max_rel": None, "nonzero_over_zero": 0,
        "atol": ATOL, "rtol": RTOL, "failures": [],
    }
    if (not isinstance(expected, np.ndarray) or expected.ndim != 2 or expected.shape[1] != COLS
            or not 1 <= len(expected) <= MAX_ROWS or expected.dtype not in (np.float32, np.float64)):
        return {**result, "reason": "invalid reference tensor"}
    if not isinstance(actual, np.ndarray) or actual.shape != expected.shape:
        return {**result, "reason": f"expected output shape {expected.shape}"}
    if actual.dtype != np.float32 or not actual.flags.c_contiguous:
        return {**result, "reason": "output must be contiguous FP32"}

    max_abs = max_rel = 0.0
    failures = result["failures"]
    result["mismatches"] = 0
    for start in range(0, len(actual), _CHUNK):
        a = actual[start:start + _CHUNK]
        e = expected[start:start + _CHUNK].astype(np.float64, copy=False)
        finite = np.isfinite(a) & np.isfinite(e)
        error = np.subtract(a, e, out=np.zeros_like(e), where=finite)
        np.abs(error, out=error)
        magnitude = np.abs(e)
        bad = ~finite | (error > ATOL + RTOL * magnitude)
        result["nonfinite"] += int(np.count_nonzero(~finite))
        result["mismatches"] += int(np.count_nonzero(bad))
        result["checked"] += a.size
        result["nonzero_over_zero"] += int(np.count_nonzero(finite & (magnitude == 0) & (a != 0)))
        max_abs = max(max_abs, float(error.max()))
        with np.errstate(over="ignore"):
            rel = np.divide(error, magnitude, out=np.zeros_like(e), where=finite & (magnitude > 0))
        max_rel = max(max_rel, float(rel.max()))
        if len(failures) < _EXAMPLES and bad.any():
            for offset in np.flatnonzero(bad)[:_EXAMPLES - len(failures)]:
                i, j = divmod(int(offset), COLS)
                failures.append({
                    "index": [start + i, j],
                    "actual": float(a[i, j]) if np.isfinite(a[i, j]) else str(a[i, j]),
                    "expected": float(e[i, j]) if np.isfinite(e[i, j]) else str(e[i, j]),
                })
    if result["checked"] > result["nonfinite"]:
        result["max_abs"] = max_abs
        if not result["nonzero_over_zero"] and math.isfinite(max_rel):
            result["max_rel"] = max_rel
    result["passed"] = result["mismatches"] == 0
    return result
