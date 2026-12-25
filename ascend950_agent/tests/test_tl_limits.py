"""Synthetic timings and model declarations, no device required."""

import unittest
from copy import deepcopy

from ascend950_agent.evaluator import context_id, evaluate
from ascend950_agent.tl.limits import assess, template
from ascend950_agent.tl.plan import signature


def result(seed=3, batches=48):
    ctx = dict(soc="Ascend950DT", operator="Fixture", shape="128x128", layout="ND", dtype="fp16",
               mode="MIX", aic=28, aiv=56, blocks=28, device="private-label", frequency="private-policy",
               scope="torch_npu_graph_event", cache="warm", seed=seed, repeats=32, warmup=3,
               inputs="input", build="fixture", golden="fixture", tilelang="private-version")
    case = dict(id="same-scene", context=ctx, origin="board",
                tensors=[dict(shape=[128, 128], dtype="fp16", io="read", passes=2)])
    key = context_id(case)
    trials = [dict(base="fixture", build=f"v{i}", context_id=key, direction=direction,
                   record="private-archive", correct=True, pairs_us=[[100, 99]] * batches)
              for i, direction in enumerate(("algorithm", "tiling", "pipeline"))]
    case.update(verification=dict(context_id=key, passed=True, record="private-path"),
                timing=dict(context_id=key, independent=True, holdout=True, record="timing",
                            samples_us=[100 + seed / 1000 if i == 0 else 100 for i in range(batches)]),
                search=dict(trials=trials, paired_holdout=True, pending=[]))
    return dict(case=case, interval_alpha=0.001)


def resource(run, kind="bound", **changes):
    term = {k: run[k] for k in ("context_id", "soc", "scope", "cache")}
    term.update(kind=kind, resource="fake-path", work=96, unit="B", per_us=1, source="fixture")
    if kind == "bound":
        term.update(basis="physical", necessity="fixture", capacity="fixture", reviewer="fixture")
    if kind == "reference":
        term.update(protocol=deepcopy(run["protocol"]), interval_us=[95, 97])
    term.update(changes)
    return term


class LimitTests(unittest.TestCase):
    def setUp(self):
        self.results = [result(), result(seed=7)]
        self.doc = template(self.results)
        self.run = self.doc["runs"][0]

    def test_empty_template_and_family_thresholds(self):
        self.assertNotIn("private-", str(self.doc))
        self.assertEqual(self.doc["schema"], "tl-limits-v1")
        self.assertEqual(self.run["resources"], [])
        rows = assess(self.results)
        self.assertEqual(rows, assess(self.results, self.doc))
        self.assertEqual([r["alpha"] for r in rows], [0.0005] * 2)
        for row, replay in zip(rows, self.results):
            self.assertEqual(row["judge"], evaluate(replay["case"], alpha=0.0005))
            self.assertEqual(row["judge"]["bound_status"], "NO_BOUND")
            self.assertEqual(row["judge"]["search_action"], "STOP_SEARCH")
            self.assertEqual(row["required_us"], 95)
            self.assertEqual(row["compatible_us"], 99)
        self.assertEqual(assess(self.results, gap=.1)[0]["required_us"], 90)
        for gap in (True, None, 0, 1, float("nan")):
            with self.assertRaises(ValueError):
                assess(self.results, gap=gap)

    def test_independent_reassessment_and_conflicts(self):
        self.run["resources"] = [resource(self.run, work=70), resource(self.run, resource="other")]
        self.doc["runs"].reverse()
        original = deepcopy((self.results, self.doc))
        first, second = assess(self.results, self.doc)
        self.assertEqual(original, (self.results, self.doc))
        self.assertEqual(first["judge"]["bound_status"], "NEAR_BOUND")
        self.assertEqual(first["judge"]["search_action"], "STOP_NEAR_BOUND")
        self.assertAlmostEqual(first["judge"]["remaining_reduction_upper"], .04)
        self.assertEqual(second["judge"]["bound_status"], "NO_BOUND")
        self.run["resources"][1]["work"] = 100
        self.assertEqual(assess(self.results, self.doc)[0]["judge"]["bound_status"], "MODEL_CONFLICT")

    def test_plan_and_reference_never_prove_physical_bound(self):
        self.run["resources"] = [resource(self.run, "plan", work="plan_bytes"),
                                 resource(self.run, "reference")]
        judge = assess(self.results, self.doc)[0]["judge"]
        self.assertEqual(judge["dominant"]["plan"]["work"], 65536)
        self.assertEqual(judge["reference_status"], "NEAR_REFERENCE")
        self.assertEqual(judge["bound_status"], "NO_BOUND")
        self.assertIsNone(judge["remaining_reduction_upper"])
        self.run["resources"].append(resource(self.run, "reference"))
        with self.assertRaises(ValueError):
            assess(self.results, self.doc)

    def test_missing_intervals(self):
        row, = assess([result(batches=11)])
        self.assertIsNone(row["required_us"])
        self.assertIsNone(row["compatible_us"])
        self.results[0]["case"]["search"]["trials"][0]["pairs_us"] = [[100, 99]]
        row = assess(self.results)[0]
        self.assertEqual(row["required_us"], 95)
        self.assertIsNone(row["compatible_us"])

    def test_reject_relabelled_or_reordered_identical_measurements(self):
        first, second = [r["case"] for r in self.results]
        self.assertNotEqual(context_id(first), context_id(second))
        second["timing"].update(samples_us=list(map(float, first["timing"]["samples_us"])), record="copy")
        for case in (first, second):
            case["search"]["trials"][0]["pairs_us"][0] = [100, 99.25]
        second["search"]["trials"].reverse()
        for check in (template, assess):
            with self.subTest(check=check), self.assertRaisesRegex(ValueError, "重复计入"):
                check(self.results)

    def test_distinct_pairs_are_kept_with_original_binding_even_for_same_seed(self):
        runs = [result(), result()]
        runs[1]["case"]["search"]["trials"][-1]["pairs_us"][-1] = [100, 99.25]
        doc = template(runs)
        for item, replay in zip(doc["runs"], runs):
            case = replay["case"]
            self.assertEqual(item["timing_sha256"], signature([case["timing"], case["search"]]))
        self.assertEqual(len(assess(runs, doc)), 2)

    def test_reject_swapped_or_edited_records(self):
        a, b = self.doc["runs"]
        altered = deepcopy(b)
        altered["protocol"]["warmup"] = 4
        for runs in ([], [a], [a, a], [a, b, b], [a, altered], [a, dict(b, seed=7.0)],
                     [a, dict(b, context_id=a["context_id"])], [a, dict(b, other=0)],
                     [a, dict(b, resources=[resource(a)])], [a, dict(b, resources=None)]):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                assess(self.results, dict(self.doc, runs=runs))
        for doc in ({}, dict(self.doc, schema="future"), dict(self.doc, extra=1)):
            with self.assertRaises(ValueError):
                assess(self.results, doc)
        with self.assertRaises(ValueError):
            assess([self.results[0]] * 2)
        self.results[1]["case"]["timing"]["samples_us"][0] += 1
        with self.assertRaises(ValueError):
            assess(self.results, self.doc)

    def test_reject_unreviewed_or_malformed_resources(self):
        bound = resource(self.run)
        ref = resource(self.run, "reference")
        missing = [{k: v for k, v in term.items() if k != key}
                   for term in (bound, ref) for key in term]
        wrong = [dict(bound, **{key: value}) for key, value in (
            ("context_id", "bad"), ("scope", "acl_event_batch"), ("cache", "cold"), ("soc", "Ascend950PR"),
            ("kind", []), ("kind", "reference"), ("basis", "measured"), ("reviewer", "demo"),
            ("necessity", ""), ("capacity", "unknown"), ("source", None), ("work", "logical_bytes"),
            ("device", "different"), ("work", True), ("work", float("nan")), ("per_us", 0),
            ("per_us", float("inf")), ("per_us", 10 ** 400), ("per_us", 1e-320))]
        bad_refs = [dict(ref, interval_us=v) for v in ([1], [96 + 1e-12, 96], [1, 2], [False, 97], None)]
        bad_refs.append(dict(ref, protocol=dict(ref["protocol"], repeats=8)))
        for term in missing + wrong + bad_refs:
            with self.subTest(term=term), self.assertRaises(ValueError):
                self.run["resources"] = [term]
                assess(self.results, self.doc)
