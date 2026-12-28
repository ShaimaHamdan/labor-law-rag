import unittest
from pathlib import Path
from unittest.mock import patch

from app.app import app
from evaluation.examples import EXAMPLES, check_example
from src.llm import INSUFFICIENT_ANSWER
from src.rag import RAG
from src.topic_excerpts import topic_excerpt


class TopicExcerptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = RAG()
        cls.rows = {r["article_number"]: r for r in cls.engine.retriever.rows}

    def test_documented_examples_through_web(self):
        readme = (
            Path(__file__)
            .resolve()
            .parents[1]
            .joinpath("README.md")
            .read_text(encoding="utf8")
        )
        candidates = [
            ["54", "53", "56", "55"],
            ["116", "111"],
            ["78"],
            ["64", "88"],
        ]
        original = self.engine.retriever.retrieve

        def retrieve(q, k, *, metrics, **kwargs):
            if q == EXAMPLES[0][0]:
                return original(q, k, metrics=metrics, **kwargs)
            metrics["route"] = "dense"
            return [self.rows[n] for n in candidates.pop(0)]

        with app.test_client() as client, patch(
            "app.app.rag_query", self.engine.query
        ), patch.object(
            self.engine.retriever, "retrieve", side_effect=retrieve
        ), patch.object(
            self.engine.llm, "_chat", side_effect=AssertionError
        ):
            for q, labels in EXAMPLES:
                with self.subTest(q=q):
                    self.assertIn(q, readme)
                    self.assertTrue(check_example(client, q, labels))

    def test_paraphrases_and_scope(self):
        for q, labels in (
            ("كم فترة التجربة وهل تتكرر؟", ["53", "54"]),
            ("هل يجوز تكرار فترة التجربة؟", ["54"]),
            ("هل يمكنني الحصول على إجازة بلا راتب؟", ["116"]),
            ("أقدر أغيب عن الدوام للبحث عن عمل خلال مهلة الإشعار؟", ["78"]),
            ("شلون أحصل على شهادة الخدمة عند انتهاء عقد العمل؟", ["64"]),
        ):
            with self.subTest(q=q):
                _, sources = topic_excerpt(q, list(self.rows.values()), None, 0.005)
                self.assertEqual([s["article_number"] for s in sources], labels)
                for s in sources:
                    self.assertTrue(all(p in s["text"] for p in s["evidence"]))

    def test_keep_the_complete_provision_and_list_header(self):
        for index, n, count in [(2, "116", 1), (3, "78", 1), (4, "64", 2)]:
            row = self.rows[n]
            text, (source,) = topic_excerpt(EXAMPLES[index][0], [row], None, 0.005)
            expected = [p.strip() for p in row["text"].splitlines()[1 : count + 1]]
            self.assertEqual(source["evidence"], expected)
            self.assertIn("\n".join(expected), text)
            self.assertNotIn("evidence", row)

    def test_no_shortcut_for_different_or_additional_facts(self):
        for q in (
            "هل أقدر آخذ إجازة بدون أجر دون موافقة صاحب العمل؟",
            "رفضوا يعطوني شهادة خدمة، كيف أشتكي؟",
            "هل أقدر آخذ إجازة بدون أجر وهل أقدر أعمل عند جهة أخرى؟",
            "ما مدة التجربة وهل يجوز تكرارها إذا تغير المدير؟",
            "هل يجوز لي التغيب للبحث عن وظيفة خلال فترة الإشعار لو استقلت؟",
            "اكتب وصفة للكيك",
        ):
            with self.subTest(q=q):
                self.assertIsNone(
                    topic_excerpt(q, list(self.rows.values()), None, 0.005)
                )

    def test_weak_ambiguous_missing_or_incomplete_evidence(self):
        a, b = self.rows["53"], self.rows["54"]
        cert = self.rows["64"]
        for rows, scores in (
            ([a], None),
            ([a, b, dict(b)], None),
            ([a, dict(b, repealed=True)], None),
            ([a, dict(b, context_lines=[])], None),
            ([a, b], {"53": 0.9, "54": 0.001}),
            ([a, b], {"53": 0.9}),
        ):
            self.assertIsNone(topic_excerpt(EXAMPLES[1][0], rows, scores, 0.005))
        missing_intro = dict(cert, text="title\n" + cert["text"].splitlines()[2])
        self.assertIsNone(topic_excerpt(EXAMPLES[4][0], [missing_intro], None, 0.005))

    def test_partial_match_keeps_normal_checks(self):
        m = {"route": "dense"}
        with patch.object(
            self.engine.llm, "_chat", return_value='{"claims":[]}'
        ) as chat:
            result = self.engine.compose(EXAMPLES[1][0], [self.rows["53"]], m)
        chat.assert_called_once()
        self.assertEqual(result, (INSUFFICIENT_ANSWER, []))
        self.assertEqual(m["outcome"], "model_abstention")

    def test_direct_number_with_final_punctuation(self):
        with patch.object(self.engine.llm, "_chat", side_effect=AssertionError):
            for q in ("نص المادة 107.", "نص المادة ١٠٧?"):
                self.assertEqual(self.engine.query(q)[1][0]["article_number"], "107")
