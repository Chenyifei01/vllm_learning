"""Static validation of mixed-kernel PTO output, without a PTO installation."""

import unittest

from ascend950_agent.tl.pto_routes import verify_control, verify_lowered


SYMBOL = "tl_cv_v0"
DIRECT = """pto.mte_l0c_ub(acc, half, layout='nz2nd', split=pto.SplitMode.M)"""
STORE = "pto.mte_ub_gm(half, out)"
LOAD = "pto.mte_gm_ub(x, raw)"
REVERSE = "pto.mte_ub_l1(positive, left)"
SET = "tl.ascend_cross_core_set_flag(2, 'PIPE_FIX', 0)"
WAIT = "tl.ascend_cross_core_wait_flag(2, 'PIPE_V', 0)"
SOURCE = f"""
raise AssertionError("never execute a saved artifact")
@pto.jit(name='tl_cv_v0_kernel', target='a5', mode='explicit', insert_sync=True)
def tl_cv_v0_kernel(x, out):
    with tl.mixed_kernel_section('cube'):
        for i in range(16):
            {DIRECT}
            {SET}
    with tl.mixed_kernel_section('vector'):
        {WAIT}
        {STORE}
"""
PRE = SOURCE.replace(WAIT, f"{LOAD}\n        {REVERSE}\n        {WAIT}")
SPILL = "pto.mte_l0c_gm(acc, workspace)"
RELOAD = "pto.mte_gm_ub(workspace, half)"
READ_L1 = "pto.mte_gm_l1_frac(workspace, left)"
WRITE_GM = "pto.mte_ub_gm(positive, workspace)"
CV = SOURCE.replace(DIRECT, SPILL).replace(STORE, f"{RELOAD}\n        {STORE}")
PRE_CV = PRE.replace(DIRECT, SPILL).replace(STORE, f"{RELOAD}\n        {STORE}")
VC = PRE.replace(DIRECT, f"{READ_L1}\n            {DIRECT}").replace(REVERSE, "\n        ".join([WRITE_GM] * 3))


class LoweredRouteTests(unittest.TestCase):
    def test_both_variants_count_sites_once(self):
        for pre, code in ((False, SOURCE), (True, PRE)):
            with self.subTest(pre=pre):
                self.assertEqual(verify_lowered(code, SYMBOL, pre),
                                 dict(mte_l0c_ub=1, mte_ub_gm=1, mte_l0c_gm=0,
                                      mte_ub_l1=int(pre), mte_gm_ub=int(pre),
                                      ascend_cross_core_set_flag=1, ascend_cross_core_wait_flag=1))
        self.assertEqual(verify_lowered(SOURCE.replace(DIRECT, f"{DIRECT}\n            {DIRECT}"),
                                        SYMBOL, False)["mte_l0c_ub"], 2)

    def test_reject_wrong_or_duplicate_kernel_and_jit(self):
        for old, new in (("def tl_cv_v0_kernel", "def another_kernel"),
                         ("@pto.jit", "@other.jit"), ("name='tl_cv_v0_kernel'", "name='another_kernel'"),
                         ("target='a5'", "target='a3'"), ("mode='explicit'", "mode='implicit'"),
                         ("insert_sync=True", "insert_sync=False"), ("insert_sync=True", "insert_sync=1"),
                         ("insert_sync=True", "insert_sync=unknown"), ("insert_sync=True", "**options")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                verify_lowered(SOURCE.replace(old, new), SYMBOL, False)
        for code in ("def broken(", SOURCE + SOURCE, SOURCE + "\ndef tl_cv_v0_kernel(): pass"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                verify_lowered(code, SYMBOL, False)

    def test_calls_only_count_in_selected_function_and_correct_sections(self):
        for op in (DIRECT, STORE, SET, WAIT, LOAD, REVERSE):
            # Keep lookalikes in comments, constants and other functions.
            extra = f"\n# {op}\ntext = {op!r}\ndef unrelated():\n    {op}\n"
            with self.subTest(op=op), self.assertRaises(ValueError):
                verify_lowered(PRE.replace(op, "pass") + extra, SYMBOL, True)
        with self.assertRaises(ValueError):
            verify_lowered(PRE.replace(STORE, f"def nested():\n            {STORE}"), SYMBOL, True)
        for old, new in (("'cube'", "'vector'"), ("'vector'", "'cube'"),
                         ("tl.mixed_kernel_section", "other.mixed_kernel_section"),
                         ("pto.mte_l0c_ub", "fake.pto.mte_l0c_ub"),
                         ("tl.ascend_cross_core_set_flag", "other.ascend_cross_core_set_flag")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                verify_lowered(PRE.replace(old, new), SYMBOL, True)

    def test_all_direct_sites_require_correct_split_and_layout(self):
        for wrong in (DIRECT.replace("SplitMode.M", "SplitMode.N"), DIRECT.replace("nz2nd", "nz2nz"),
                      DIRECT.replace("pto.SplitMode.M", "other.SplitMode.M"), "pto.mte_l0c_ub(acc, half)"):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                verify_lowered(SOURCE.replace(DIRECT, f"{DIRECT}\n            {wrong}"), SYMBOL, False)

    def test_reject_intermediate_gm_store_and_unrequested_reverse_path(self):
        with self.assertRaisesRegex(ValueError, "mte_ub_l1"):
            verify_lowered(PRE, SYMBOL, False)
        with self.assertRaisesRegex(ValueError, "mte_l0c_gm"):
            verify_lowered(SOURCE + "\n    pto.mte_l0c_gm(acc, work)\n", SYMBOL, False)
        with self.assertRaisesRegex(ValueError, "mte_ub_gm"):
            verify_lowered(SOURCE.replace(STORE, f"pass\n    {STORE}"), SYMBOL, False)


class ControlRouteTests(unittest.TestCase):
    def test_cv_replaces_only_cube_output_transfer(self):
        for pre, code in ((False, CV), (True, PRE_CV)):
            with self.subTest(pre=pre):
                counts = verify_control(code, SYMBOL, pre, "cv")
                self.assertEqual((counts["mte_l0c_gm"], counts["mte_l0c_ub"]), (1, 0))
                self.assertEqual((counts["mte_gm_ub"], counts["mte_ub_l1"]), (1 + int(pre), int(pre)))
                with self.assertRaisesRegex(ValueError, "mte_l0c_gm"):
                    verify_lowered(code, SYMBOL, pre)
        for code in (CV.replace(SPILL, "pass"), CV.replace(RELOAD, "pass"), CV.replace(STORE, "pass"),
                     CV.replace(SPILL, f"{SPILL}\n            {DIRECT}"),
                     CV.replace(SPILL, "pass").replace(STORE, f"{SPILL}\n        {STORE}")):
            with self.subTest(code=code), self.assertRaises(ValueError):
                verify_control(code, SYMBOL, False, "cv")
        with self.assertRaisesRegex(ValueError, "mte_ub_l1"):
            verify_control(CV, SYMBOL, True, "cv")

    def test_vc_replaces_only_vector_input_transfer(self):
        counts = verify_control(VC, SYMBOL, True, "vc")
        self.assertEqual((counts["mte_ub_gm"], counts["mte_gm_l1_frac"], counts["mte_ub_l1"]), (4, 1, 0))
        self.assertEqual((counts["mte_l0c_ub"], counts["mte_l0c_gm"]), (1, 0))
        with self.assertRaisesRegex(ValueError, "前置 ReLU"):
            verify_control(VC, SYMBOL, False, "vc")
        for code in (VC.replace(WRITE_GM, "pass", 1), VC.replace(READ_L1, "pass"),
                     VC.replace(LOAD, "pass"), VC.replace(DIRECT, "pass"),
                     VC.replace(LOAD, f"{LOAD}\n        {REVERSE}"),
                     VC.replace(DIRECT, f"{DIRECT}\n            {SPILL}"),
                     VC.replace(READ_L1, "pass").replace(STORE, f"{READ_L1}\n        {STORE}")):
            with self.subTest(code=code), self.assertRaises(ValueError):
                verify_control(code, SYMBOL, True, "vc")

    def test_controls_keep_symbol_decorator_and_sync_checks(self):
        for direction, code in (("vc", VC), ("cv", PRE_CV)):
            for old, new in ((SET, "pass"), (WAIT, "pass"), ("insert_sync=True", "insert_sync=False"),
                             (SYMBOL, "tl_other_v0")):
                with self.subTest(direction=direction, old=old), self.assertRaises(ValueError):
                    verify_control(code.replace(old, new), SYMBOL, True, direction)
        with self.assertRaises(ValueError):
            verify_control(PRE, SYMBOL, True, "both")

    def test_direct_route_contract_ignores_unrelated_l1_loads(self):
        self.assertEqual(verify_lowered(PRE, SYMBOL, True),
                         verify_lowered(PRE.replace(DIRECT, f"{READ_L1}\n            {DIRECT}"), SYMBOL, True))
