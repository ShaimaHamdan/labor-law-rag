"""The comparison operates on the same case IDs, without model calls in tests."""

import unittest
from unittest.mock import patch
from evaluation.compare import compare


class TestBenchmarkComparison(unittest.TestCase):
    def setUp(self):
        samples = [
            ("topic", "سؤال أول", ["77", "80"]),
            ("topic", "سؤال ثان", ["81"]),
            ("number", "نص المادة ٧٧", ["77"]),
            ("negative", "سؤال خارج الموضوع", []),
        ]
        suite = patch("evaluation.compare.cases", return_value=samples)
        suite.start()
        self.addCleanup(suite.stop)
        rows = [
            dict(group=group, question=q, gold=gold, found=gold.copy(), ms=1.0)
            for group, q, gold in samples[:3]
        ]
        self.old = dict(mode="baseline", results=[dict(row) for row in rows])
        self.new = dict(mode="adaptive", version=7, results=list(reversed(rows)))

    def test_recompute_from_rankings_not_archived_metrics(self):
        self.old["results"][0].update(found=["77", "77"], **{"recall@5": 1})
        self.old["results"][1].update(found=[], ms=3)
        self.old["results"][2].update(found=[])
        before, after, old_number, new_number = compare(self.old, self.new)
        self.assertEqual(before["recall@5"], 0.25)
        self.assertEqual(before["p50_ms"], 2.0)
        self.assertEqual(before["all_at_5"], 0)
        self.assertEqual(after["n"], 2)
        self.assertEqual(after["all_at_5"], 2)
        self.assertEqual(old_number["top1_hits"], 0)
        self.assertEqual(new_number["top1_hits"], 1)

    def test_incompatible_inputs_are_rejected(self):
        rows = self.new["results"]
        for change in (
            dict(mode="answers"),
            dict(quick=True),
            dict(version=6),
            dict(results=rows[:-1]),
            dict(results=rows + rows[:1]),
            dict(results=[dict(rows[0], gold=["55"]), *rows[1:]]),
            dict(results=[dict(rows[0], ms=float("nan")), *rows[1:]]),
            dict(results=[dict(rows[0], found="77"), *rows[1:]]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(self.old, {**self.new, **change})

    def test_metrics_only_export(self):
        for summary in compare(self.old, self.new):
            self.assertFalse(
                {"question", "answer", "raw", "found", "stages"} & summary.keys()
            )
