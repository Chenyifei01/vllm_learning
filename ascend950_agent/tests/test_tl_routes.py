"""Host-only checks for the TileLang copy-site inventory."""

import unittest

from ascend950_agent.tl.cv import _emit
from ascend950_agent.tl.routes import inspect_routes


class RouteTests(unittest.TestCase):
    def test_generated_kernel_counts_sites_and_both_vector_halves(self):
        source = _emit(dict(id=0, tile=64, width=128, stages=2, blocks=1), 256, 64, 256)
        result = inspect_routes(source)
        self.assertEqual(result["counts"], {"GM->L1": 2, "L0C->UB": 1, "UB->GM": 1,
                                            "UB->L1": 0, "L0C->GM": 0, "unknown": 0})
        self.assertEqual([s["logical_bytes"] for s in result["copies"][:2]], [64 * 64 * 2, 64 * 128 * 2])
        direct, store = result["copies"][-2:]
        self.assertEqual((direct["src"], direct["dst"]), ("acc", "half"))
        for site in (direct, store):
            self.assertEqual(site["op"], "dual_copy")
            self.assertEqual(site["logical_bytes"], 64 * 128 * 4)
            self.assertIn("T.dual_copy", source.splitlines()[site["line"] - 1])

    def test_reverse_direction_excludes_layout_padding_and_supports_column_split(self):
        result = inspect_routes("""
rows = 64
dtype = T.bfloat16
def kernel():
    ub = T.alloc_shared((rows + 1, 64), dtype)
    p = T.alloc_l1(shape=(rows * 2, 64), dtype=dtype)
    T.annotate_layout({ub: custom_layout(ub)})
    T.dual_copy(ub[:rows, :], p)
    T.dual_copy(ub, p)
    a = T.alloc_l0c((128, 64), "float32")
    b = T.alloc_shared((128, 32), T.float32)
    T.dual_copy(dst=b, src=a)
""")
        self.assertEqual(result["counts"]["UB->L1"], 2)
        self.assertEqual(result["counts"]["L0C->UB"], 1)
        self.assertEqual([s["logical_bytes"] for s in result["copies"]], [16384, None, 32768])

    def test_gm_round_trip_is_not_direct(self):
        report = inspect_routes("""
def body(work: T.Tensor((8192,), T.float32), result: T.Buffer((64, 128), "float32")):
    gm = T.reshape(work, (64, 128))
    acc = T.alloc_l0c((2, 64, 128), T.float32)
    tmp = T.alloc_shared((32, 128), "float32")
    T.copy(acc[i, :, :], gm)
    T.copy(gm[0:32, :], tmp)
    T.copy(tmp, result[slice(row, row + 32), :])
""")
        self.assertEqual(report["counts"]["L0C->UB"], 0)
        self.assertEqual([(s["route"], s["line"], s["logical_bytes"]) for s in report["copies"]],
                         [("L0C->GM", 6, 32768), ("GM->UB", 7, 16384), ("UB->GM", 8, 16384)])

    def test_unresolved_macro_arguments_and_reassignments_do_not_inherit_storage(self):
        report = inspect_routes("""
acc = T.alloc_l0c((64, 64), "float32")
tmp = T.alloc_shared((32, 64), "float32")
@T.macro
def stage(acc, tmp):
    T.dual_copy(acc, tmp)
def another(tmp):
    T.dual_copy(acc, tmp)
if condition:
    acc = opaque()
T.dual_copy(acc, tmp)
tmp = T.reshape(missing, (32, 64))
T.copy(tmp, missing)
""")
        self.assertEqual(report["counts"]["unknown"], 4)
        self.assertEqual(report["counts"]["L0C->UB"], 0)
        self.assertEqual([s["dst_space"] for s in report["copies"]], ["unknown", "unknown", "UB", "unknown"])
        self.assertTrue(all(s["logical_bytes"] is None for s in report["copies"]))

    def test_dynamic_extent_cast_and_strides_do_not_guess_bytes(self):
        report = inspect_routes("""
def body(n):
    a = T.alloc_l0c((64, 128), "float32")
    b = T.alloc_shared((32, 128), "float32")
    T.dual_copy(a[:n, :], b)
    T.dual_copy(a[:, ::2], b)
    T.dual_copy(a, T.alloc_shared((32, 128), "float16"))
    T.dual_copy(a, T.alloc_shared((n, 128), "float32"))
    T.dual_copy(a[:65, :], b)
""")
        self.assertEqual(report["counts"]["L0C->UB"], 5)
        self.assertTrue(all(s["logical_bytes"] is None for s in report["copies"]))

    def test_loop_local_storage_is_not_assumed_after_a_possibly_empty_loop(self):
        report = inspect_routes("""
from tilelang.ascend import language as T
def body(n):
    tmp = T.alloc_shared((32, 64), "float32")
    for i in T.serial(n):
        a = T.alloc_l0c((64, 64), T.float32)
        T.dual_copy(a, tmp)
    T.dual_copy(a, tmp)
""")
        self.assertEqual([s["route"] for s in report["copies"]], ["L0C->UB", "unknown"])

    def test_python_source_never_runs_and_lookalikes_are_ignored(self):
        report = inspect_routes("""
raise RuntimeError("source must not run")
# T.dual_copy(acc, ub)
text = 'T.dual_copy(acc, ub)'
other.dual_copy(acc, ub)
obj.T.copy(acc, ub)
def unrelated(T):
    T.copy(acc, ub)
import another_module as T
T.copy(acc, ub)
""")
        self.assertEqual(report["copies"], [])
        with self.assertRaises(SyntaxError):
            inspect_routes("T.copy(")
