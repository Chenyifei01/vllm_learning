"""Synthetic fixtures exercising the board contract, stored only in temporary folders."""

import json
import tempfile
import unittest
from pathlib import Path

from ascend950_agent.evaluator import context_id
from ascend950_agent.offline.memory import recall, remember, signature


QUERY = dict(operator="RMSNorm", soc="Ascend950DT", shape="128x4096", dtype="fp32",
             layout="ND", mode="SIMD", family="reduction")
NOTE = dict(build="candidate-x", change="加一组输入缓冲", hypothesis="使读取与计算重叠", family="reduction")


def case(candidate=80, **context):
    ctx = {k: v for k, v in QUERY.items() if k != "family"}
    ctx.update(device="private-card", frequency="fixed", cache="warm", aiv=56,
               scope="acl_event_batch", inputs="private-input", golden="private-ref", build="base")
    ctx.update(context)
    raw = dict(id="test-fixture", origin="board", context=ctx)
    record = dict(context_id=context_id(raw), record="private-file")
    trial = dict(record, build=NOTE["build"], base="base", direction="pipeline",
                 correct=True, pairs_us=[[100, candidate] for _ in range(20)])
    return dict(raw, verification=dict(record, passed=True),
                timing=dict(record, independent=True, holdout=True, samples_us=[100] * 20),
                search=dict(paired_holdout=True, trials=[trial]))


class OfflineMemoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "notes"

    def test_rejudge_redact_and_deduplicate(self):
        self.assertEqual(recall(self.root, QUERY), [])
        raw = case()
        raw["search"]["trials"][0]["decision"] = "BELOW_TARGET"
        entry = remember(self.root, raw, **NOTE)
        self.assertEqual(entry["decision"], "BETTER")
        self.assertAlmostEqual(entry["gain"]["median"], 0.2)
        self.assertEqual(remember(self.root, raw, **NOTE), entry)
        with self.assertRaises(ValueError):
            remember(self.root, raw, **dict(NOTE, change="另一种描述"))
        path, = self.root.glob("*.json")
        text = path.read_text(encoding="utf-8")
        for keyword in ("private-", NOTE["build"], "samples_us", "pairs_us"):
            self.assertNotIn(keyword, text)
        hint, = recall(self.root, QUERY)
        self.assertEqual(hint["id"], entry["id"])
        self.assertTrue(hint["requires_revalidation"])
        self.assertNotIn("gain", hint)
        self.assertNotIn("policy", hint)

    def test_priority_and_cross_family_filters(self):
        remember(self.root, case(operator="LayerNorm"), **NOTE)
        remember(self.root, case(shape="32x4096"), **NOTE)
        remember(self.root, case(99), **NOTE)
        hits = recall(self.root, QUERY)
        self.assertEqual([t["scope"] for t in hits], ["exact", "same_operator", "family"])
        self.assertEqual(hits[0]["decision"], "BELOW_TARGET")
        self.assertEqual(recall(self.root, QUERY, limit=1), hits[:1])
        for k, v in dict(soc="Ascend950PR", dtype="fp16", layout="NZ", mode="SIMT", family="mixed").items():
            self.assertEqual(recall(self.root, {**QUERY, k: v}), [])
        with self.assertRaises(ValueError):
            recall(self.root, QUERY, limit=-1)

    def test_input_signature_prevents_broadcast_confusion(self):
        raw = case()
        tensors = [dict(name=k, shape=shape, io=io, dtype="fp32")
                   for k, shape, io in (("x", [128, 4096], "read"), ("gamma", [4096], "read"),
                                        ("y", [128, 4096], "write"))]
        raw["tensors"] = tensors
        for record in [raw["timing"], raw["verification"], *raw["search"]["trials"]]:
            record["context_id"] = context_id(raw)
        remember(self.root, raw, **NOTE)
        query = dict(QUERY, signature=signature(tensors))
        self.assertEqual(recall(self.root, query)[0]["scope"], "exact")
        tensors[1]["shape"] = [128, 4096]
        query["signature"] = signature(tensors)
        self.assertEqual(recall(self.root, query)[0]["scope"], "same_operator")

    def test_reject_unqualified_or_incomplete_evidence(self):
        for field, key, value in [
            ("trial", "direction", "control"), ("trial", "correct", False),
            ("trial", "base", "wrong-build"), ("trial", "context_id", "wrong"),
            ("trial", "record", ""), ("trial", "pairs_us", [[100, 98]] * 20),
            ("trial", "pairs_us", [[100, 81]] * 5), ("trial", "pairs_us", [[102, 81]] * 20),
            ("timing", "holdout", False), ("timing", "independent", False),
            ("verification", "passed", False), ("search", "paired_holdout", False),
        ]:
            raw = case()
            data = raw["search"]["trials"][0] if field == "trial" else raw[field]
            data[key] = value
            with self.subTest(field=field, key=key, value=value), self.assertRaises(ValueError):
                remember(self.root, raw, **NOTE)
        incomplete = case()
        del incomplete["timing"]["context_id"]
        for raw in (dict(case(), origin="demo"), case(device="simulated"), case(cache="unknown"),
                    incomplete, {"origin": "board"}, {"cases": []}):
            with self.assertRaises(ValueError):
                remember(self.root, raw, **NOTE)
        for invalid in (dict(change=""), dict(hypothesis="  "), dict(build="absent"), dict(family="any")):
            with self.assertRaises(ValueError):
                remember(self.root, case(), **dict(NOTE, **invalid))
        self.assertFalse(self.root.exists())

    def test_refuse_corrupted_notes(self):
        remember(self.root, case(), **NOTE)
        path, = self.root.glob("*.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        data["decision"] = "BELOW_TARGET"
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "校验"):
            recall(self.root, QUERY)
