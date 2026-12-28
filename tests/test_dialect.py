import json
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from app.app import app
from evaluation.dialect import CASES, EXCERPTS, OVERVIEW, RESIGNED, check_rights
from src import settlement
from src.arabic import analyze
from src.config import Settings
from src.context import intent
from src.conversation import answer_turn
from src.llm import INSUFFICIENT_ANSWER
from src.rag import RAG
from src.topic_excerpts import topic_excerpt

QUESTION = "ايش حقوق العامل عن انتهاء العمل؟"


class DialectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = RAG()
        cls.r = cls.engine.retriever

    def test_dialect_variants_end_to_end_without_generation(self):
        with app.test_client() as client, patch(
            "app.app.rag_query", self.engine.query
        ), patch.object(self.r, "embed", side_effect=AssertionError), patch.object(
            self.engine.llm, "_chat", side_effect=AssertionError
        ):
            for q, labels in CASES:
                with self.subTest(question=q):
                    self.assertTrue(check_rights(client, q, labels))

    def test_search_language_and_scope(self):
        self.assertEqual(intent(QUESTION), "list")
        self.assertIn("عند انتهاء العمل", analyze(QUESTION).search)
        self.assertEqual(
            settlement.plan("وش حقوقي لمن ينتهي عقدي؟"), settlement.OVERVIEW
        )
        self.assertEqual(
            settlement.plan("وش حقوق العامل عند انتهاء عقده؟"), settlement.OVERVIEW
        )
        employer = "أنا صاحب العمل، وش حقوقي إذا خلص العقد؟"
        self.assertNotIn("حقوق العامل", analyze(employer).search)
        self.assertFalse(settlement.plan(employer))
        self.assertIn("ما انتهى", analyze("وش حقوقي إذا ما خلص عقدي؟").search)
        self.assertIn("لم", analyze("إذا لم ينته عقدي وش حقوقي؟").search)
        self.assertIn("ساعات العمل الإضافية", analyze("وش بدل الأوفرتايم؟").search)
        self.assertEqual(analyze("المدير ضربني").actor, "manager")
        self.assertEqual(analyze("أنا ضربت المدير").actor, "worker")

    def test_no_guessing_or_dropping_details(self):
        for q in (
            "وش حقوقي إذا ما انتهى عقدي؟",
            "إيش حقوق العامل أثناء العمل؟",
            "وش حقوق صاحب العمل عند انتهاء العقد؟",
            "إيش حقوق العامل عن انتهاء العمل إذا كان تحت التجربة؟",
            "خلص دوامي وش حقوقي؟",
            "وش حقوقي بعد نهاية الخدمة وكيف أرفع شكوى؟",
            "استقلت بعد ٣ سنين كم مستحقاتي؟",
            "ما استقلت وش حقوقي؟",
            "فصلوني بدون سبب وش حقوقي؟",
            "ايش حقوق العامل عن انتهاء العمل حسب المادة 80؟",
            "كيف يحسبون الأوفرتايم إذا راتبي ٥٠٠٠؟",
            "ينفع إجازة بدون راتب بدون موافقتهم؟",
            "كم يوم إجازتي السنوية وهل أقدر أبيعها؟",
        ):
            with self.subTest(question=q):
                self.assertFalse(settlement.plan(q))
                self.assertFalse(settlement.broad_rights(q))
                self.assertIsNone(topic_excerpt(q, self.r.rows, None, 0.005))

    def test_each_excerpt_cites_the_original_paragraph(self):
        for q, labels in EXCERPTS:
            with self.subTest(question=q):
                text, sources = topic_excerpt(q, self.r.rows, None, 0.005)
                self.assertEqual([s["article_number"] for s in sources], labels)
                for source in sources:
                    for line in source["evidence"]:
                        self.assertIn(line, source["text"])
                        self.assertIn(line, text)

    def test_signed_follow_up_and_new_question(self):
        with app.test_client() as client, patch("app.app.rag_query", self.engine.query):

            def post(q, prior=None):
                data = {"question": q}
                if prior:
                    data["context"] = prior["context"]
                return json.loads(client.post("/ask", json=data).data.splitlines()[-1])

            unclear = post("وش حقوقي؟")
            self.assertFalse(unclear["sources"])
            self.assertIn("عند انتهاء العقد", unclear["options"])
            start = post("عند انتهاء العقد", unclear)
            self.assertEqual([s["article_number"] for s in start["sources"]], OVERVIEW)
            self.assertIn("مدة الخدمة", start["answer"])
            self.assertNotIn("استقلت", start["answer"])
            for q, expected in (
                ("متى تنزل مستحقاتي؟", ["88"]),
                ("ورصيد الإجازات؟", ["111"]),
                ("طيب لو استقلت؟", RESIGNED),
                ("نص المادة 107", ["107"]),
            ):
                self.assertEqual(
                    [s["article_number"] for s in post(q, start)["sources"]], expected
                )
            self.assertFalse(post("نص المادة ٩٩٩", start)["sources"])

    def test_new_conditions_survive_follow_up(self):
        ask = Mock(return_value=("checked", []))
        q = "لا ما استقلت، فصلوني أثناء التجربة"
        answer_turn(ask, q, {"stage": "settlement"})
        ask.assert_called_once_with(q)

    def test_unverified_topic_gives_a_hint_without_claims_or_sources(self):
        ask = Mock(return_value=(INSUFFICIENT_ANSWER, []))
        response = answer_turn(ask, "عندي مشكلة في إجازتي")
        self.assertFalse(response["sources"])
        self.assertIn("نوع الإجازة", response["answer"])
        self.assertNotIn("context", response)
        self.assertEqual(
            answer_turn(ask, "نص المادة ٩٩٩")["answer"], INSUFFICIENT_ANSWER
        )

    def test_weak_or_missing_part_blocks_overview(self):
        model = Mock()
        model.predict.return_value = [0.9, 0.001, 0.8, 0.8]
        with patch.object(self.r, "cross_encoder", model):
            m = {}
            self.assertEqual(
                self.engine.query(QUESTION, metrics=m, use_cache=False),
                (INSUFFICIENT_ANSWER, []),
            )
            self.assertEqual(m["low_confidence"], "relevance")
            self.assertEqual(len({q for q, text in model.predict.call_args.args[0]}), 4)
        with patch.object(self.r, "lexical", return_value=[]):
            self.assertEqual(
                self.engine.query(QUESTION, use_cache=False), (INSUFFICIENT_ANSWER, [])
            )
        self.assertFalse(self.r.retrieve(QUESTION, 2))

    def test_changed_number_text_or_source_never_reuses_summary(self):
        rows = self.r.retrieve(QUESTION, 5)
        for changes in (
            dict(article_number="100"),
            dict(text=rows[0]["text"].replace("أسبوع", "شهر")),
            dict(repealed=True),
            dict(context_lines=[]),
        ):
            changed = [dict(rows[0], **changes), *rows[1:]]
            self.assertIsNone(settlement.answer(QUESTION, changed, False))
        self.assertIsNone(settlement.answer(QUESTION, rows[::-1], False))
        self.assertIsNone(settlement.answer(QUESTION, rows[:-1], False))

    def test_quotes_only_and_hybrid(self):
        engine = RAG(
            replace(Settings.from_root(), quotes_only=True, retrieval_mode="hybrid")
        )
        answer, sources = engine.query(QUESTION)
        self.assertEqual([s["article_number"] for s in sources], OVERVIEW)
        self.assertNotIn("هذه أبرز الحقوق", answer)
        self.assertNotIn("واجبات العمال", answer)
        for source in sources:
            self.assertIn("\n".join(source["evidence"]), answer)
            self.assertNotIn(
                "evidence", self.r.rows[self.r.lookup[source["article_number"]]]
            )
