import json
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from app.app import app
from evaluation.dialect import OVERVIEW, RESIGNED
from evaluation.disputes import ORIGINAL
from src.conversation import answer_turn
from src.planned_retrieval import source_id
from src.rag import RAG


class SeparationTests(unittest.TestCase):
    def setUp(self):
        self.engine = RAG()
        self.client = app.test_client()
        self.ask = patch("app.app.rag_query", wraps=self.engine.query).start()
        self.addCleanup(patch.stopall)

    def post(self, question, prior=None):
        body = {"question": question}
        if prior:
            body["context"] = prior["context"]
        response = self.client.post("/ask", json=body)
        self.assertEqual(response.status_code, 200)
        result = json.loads(response.data.splitlines()[-1])
        self.assertEqual(result["type"], "result")
        return result

    def test_original_never_searches_or_suggests_articles(self):
        for q in (
            "انفصلت",
            "أنا إنفصلت!",
            "السلام عليكم، لو سمحت أنا اِنْفَصَلْتُ",
            "فُصلت",
            "انفصلت أمس",
            "انفصلت من الدوام",
            "طيب أنا انفصلت من الدوام وش حقوقي؟",
            "انفصلت وش أسوي؟",
        ):
            with self.subTest(q=q):
                result = self.post(q)
                self.assertEqual(result["sources"], [])
                self.assertIn("علاقة العمل", result["answer"])
                self.assertNotRegex(result["answer"], "حمل|إصابة|155|135|77")
                self.assertIn("فصلني صاحب العمل", result["options"])
        self.ask.assert_not_called()

    def test_engine_does_not_plan_embed_or_draft_even_with_old_context(self):
        engine = self.engine
        wrong = [
            engine.retriever.rows[engine.retriever.lookup[n]] for n in ("155", "135")
        ]
        with patch.object(
            engine.retriever, "retrieve", side_effect=AssertionError
        ), patch.object(engine.llm, "_chat", side_effect=AssertionError):
            for mode in ("adaptive", "hybrid", "dense", "bm25"):
                engine.settings = replace(engine.settings, retrieval_mode=mode)
                metrics = {}
                result = engine.query("انفصلت", metrics=metrics)
                self.assertEqual(metrics["outcome"], "clarification")
                self.assertEqual(metrics["retrieved"], [])
                self.assertFalse(result[1])
                self.assertEqual(result, engine.compose("انفصلت", wrong, {}))
        self.assertFalse(engine.cache)

    def test_signed_choices_and_manual_short_replies(self):
        start = self.post("انفصلت")
        for q in ("فصلني صاحب العمل", "فصلوني", "طردوني", "فصلوني تعسفي", "تعسفي"):
            dismissed = self.post(q, start)
            self.assertFalse(dismissed["sources"])
            self.assertIn("التعويض عن الفصل", dismissed["options"])
        for q in ("نعم", "من العمل", "ما أدري", "وش أسوي؟"):
            pending = self.post(q, start)
            self.assertFalse(pending["sources"])
            self.assertIn("استقلت", pending["options"])
        self.ask.assert_not_called()
        for q, ctx, expected in (
            ("استقلت", start, RESIGNED),
            ("انتهت مدة عقدي", start, OVERVIEW),
            ("مستحقاتي عند انتهاء العمل", dismissed, OVERVIEW),
            ("وش حقوقي؟", dismissed, OVERVIEW),
            ("نص المادة 155", start, ["155"]),
            ("نص المادة ١٣٥", dismissed, ["135"]),
        ):
            with self.subTest(q=q):
                self.assertEqual(
                    [source_id(s) for s in self.post(q, ctx)["sources"]], expected
                )

    def test_offline_compensation_and_procedure_remain_distinct(self):
        with patch.object(
            self.engine.llm, "_chat", side_effect=ConnectionError
        ), patch.object(self.engine.retriever, "embed", side_effect=ConnectionError):
            dismissed = self.post("فصلني صاحب العمل", self.post("انفصلت"))
            compensation = self.post("التعويض عن الفصل", dismissed)
            self.assertEqual([source_id(s) for s in compensation["sources"]], ["77"])
            steps = self.post("كيف أعترض على الفصل؟", dismissed)
            self.assertEqual(
                [source_id(s) for s in steps["sources"]],
                ["77", "hrsd-settlement", "moj-filing"],
            )

    def test_outside_work_and_corrections_do_not_become_dismissal(self):
        start = self.post("انفصلت")
        for q in ("ما أقصد العمل", "لا", "انفصلت عن زوجي"):
            reply = self.post(q, start)
            self.assertFalse(reply["sources"])
            self.assertNotIn("context", reply)
        self.assertFalse(self.post("ما فصلوني", self.post("فصلوني"))["sources"])
        self.ask.assert_not_called()

    def test_specific_facts_and_new_questions_survive_pending_clarification(self):
        for q in (
            ORIGINAL,
            "هل يجوز فصلي أثناء الحمل؟",
            "فصلوني تعسفي وش أسوي؟",
            "انفصلت في فترة التجربة وش الإجراء؟",
            "ما استقلت، فصلوني وأنا في إجازة الوضع",
            "كيف يحسبون الأوفرتايم؟",
            "قارن المادة 77 والمادة 80",
        ):
            with self.subTest(q=q):
                ask = Mock(return_value=("ok", []))
                answer_turn(ask, q, {"stage": "separation"})
                ask.assert_called_once_with(q)
