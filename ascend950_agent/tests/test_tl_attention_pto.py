"""Check the two-GEMM Attention route without loading the PTO runtime."""

import unittest

from ascend950_agent.tl.pto_routes import verify_attention


SYMBOL = "tl_attention_v0"
QK = "_tl_gemm_l1.run_l1_tile(q, k, scores)"
PV = "_tl_gemm_l1_1.run_l1_tile(p, v, partial)"
READ = "pto.mte_gm_l1_frac(k_in, k)"
SCORES = "pto.mte_l0c_ub(scores, s_ub, split=pto.SplitMode.M, layout='nz2nd')"
PARTIAL = "pto.mte_l0c_ub(partial, pv_ub, split=pto.SplitMode.M, layout='nz2nd')"
SEND = "pto.mte_ub_l1(p_ub, p)"
STORE = "pto.mte_ub_gm(acc, out)"
SET = "tl.ascend_cross_core_set_flag(4, 'PIPE_FIX', 0)"
WAIT = "tl.ascend_cross_core_wait_flag(4, 'PIPE_V', 0)"
SOURCE = f"""
raise AssertionError("saved code must never run")
@pto.jit(name='{SYMBOL}_kernel', target='a5', mode='explicit', insert_sync=True)
def {SYMBOL}_kernel(q_in, k_in, v_in, out):
    with tl.mixed_kernel_section('cube'):
        pto.mte_gm_l1_frac(q_in, q)
        for step in range(8):
            {READ}
            {QK}
            {SCORES}
            {SET}
            pto.mte_gm_l1_frac(v_in, v)
            {PV}
            {PARTIAL}
    with tl.mixed_kernel_section('vector'):
        {WAIT}
        if subblock == 0:
            {SEND}
            {STORE}
        else:
            {SEND}
            {STORE}
"""


class AttentionPtoTests(unittest.TestCase):
    def test_counts_are_static_sites_in_the_selected_kernel(self):
        extra = f"\ndef helper():\n    {QK}\n    pto.mte_gm_ub(x, y)\n"
        expected = dict(run_l1_tile=2, mte_gm_l1_frac=3, mte_l0c_ub=2, mte_ub_l1=2,
                        mte_ub_gm=2, mte_gm_ub=0, mte_l0c_gm=0,
                        ascend_cross_core_set_flag=1, ascend_cross_core_wait_flag=1)
        # Equal GEMM shapes can use the same helper at both call sites.
        for helper in ("_tl_gemm_l1", "_tl_gemm_l1_1"):
            with self.subTest(helper=helper):
                source = SOURCE.replace("_tl_gemm_l1_1", helper)
                self.assertEqual(verify_attention(source + extra, SYMBOL), expected)

    def test_missing_and_extra_sites(self):
        for op in (QK, PV, READ, SCORES, PARTIAL, SEND, STORE):
            for replacement in ("pass", f"{op}\n            {op}"):
                with self.subTest(op=op, replacement=replacement), self.assertRaises(ValueError):
                    verify_attention(SOURCE.replace(op, replacement, 1), SYMBOL)
        for op in ("pto.mte_l0c_gm(partial, tmp)", "pto.mte_gm_ub(tmp, p)"):
            site = QK if "l0c" in op else SEND
            with self.subTest(op=op), self.assertRaises(ValueError):
                verify_attention(SOURCE.replace(site, f"{site}\n            {op}", 1), SYMBOL)

    def test_wrong_section_and_fake_helpers(self):
        for op, other in ((READ, SEND), (PV, STORE), (SCORES, SEND), (SEND, QK), (STORE, PV)):
            moved = SOURCE.replace(op, "pass", 1).replace(other, f"{other}\n            {op}", 1)
            with self.subTest(op=op), self.assertRaises(ValueError):
                verify_attention(moved, SYMBOL)
        for fake in ("pto.run_l1_tile(q, k, scores)", "other." + QK, "lambda: " + QK,
                     f"def helper():\n                {QK}"):
            with self.subTest(fake=fake), self.assertRaises(ValueError):
                verify_attention(SOURCE.replace(QK, fake), SYMBOL)

    def test_both_transfers_require_m_split_and_nz2nd(self):
        for site in (SCORES, PARTIAL):
            for old, new in (("nz2nd", "nz2nz"), ("SplitMode.M", "SplitMode.N")):
                with self.subTest(site=site, new=new), self.assertRaises(ValueError):
                    verify_attention(SOURCE.replace(site, site.replace(old, new)), SYMBOL)

    def test_jit_symbol_and_flags(self):
        for source in (SOURCE.replace("insert_sync=True", "insert_sync=False"), SOURCE + SOURCE,
                       SOURCE.replace(SYMBOL, "different"), SOURCE.replace("target='a5'", "target='a3'")):
            with self.subTest(source=source), self.assertRaises(ValueError):
                verify_attention(source, SYMBOL)
        for flag in (SET, WAIT):
            for suffix in (f"\n    {flag}\n", f"\ndef unrelated():\n    {flag}\n"):
                with self.subTest(flag=flag, suffix=suffix), self.assertRaises(ValueError):
                    verify_attention(SOURCE.replace(flag, "pass") + suffix, SYMBOL)
