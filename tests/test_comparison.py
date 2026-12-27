import json
import re
import unittest
from unittest.mock import patch

from app.app import app
from evaluation.benchmark import run_case
from evaluation.independent import audit_citations
from src.article_briefs import article_overview
from src.context import CLAIM_LIMITS, intent
from src.evidence import check_numbers, Reject
from src.llm import INSUFFICIENT_ANSWER, token_budget
from src.rag import RAG

QUESTION = "ايش هي مبررات مادة 80 و ايش الفرق عن المادة 77"


class TestComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = RAG()
        cls.corpus = {
            row["article_number"]: row["text"] for row in cls.rag.retriever.rows
        }

    def test_intent_and_limits(self):
        for q in (
            QUESTION,
            "وش أسباب الفصل وايش الفرق بين المادتين؟",
            "ما الحالات وما الفرق؟",
        ):
            self.assertEqual(intent(q), "multi_list")
        self.assertEqual(intent("وش مبررات الفصل؟"), "list")
        self.assertEqual(intent("ايش الفرق عن المادة 77؟"), "multi")
        self.assertEqual(CLAIM_LIMITS[intent(QUESTION)], 12)
        self.assertEqual(token_budget(intent(QUESTION), 1280), 1280)
        self.assertEqual(token_budget(intent(QUESTION), 512), 512)

    def test_question_covers_both_and_all_nine_items(self):
        with patch.object(
            self.rag.llm, "_chat", side_effect=AssertionError
        ), patch.object(self.rag.retriever, "embed", side_effect=AssertionError):
            row = run_case(self.rag, "answers", ("topic", QUESTION, ["80", "77"]))
        self.assertEqual(row["stages"]["outcome"], "article_overview")
        self.assertEqual(row["found"], ["80", "77"])
        answer = row["answer"]
        self.assertEqual(
            re.findall(r"^(\d+)\. ", answer, re.M), [str(i) for i in range(1, 10)]
        )
        for constraint in (
            "اعتراضه",
            "24 ساعة",
            "أكثر من 30",
            "أكثر من 15",
            "20 يومًا",
            "10 أيام",
            "المتبقية",
            "15 يومًا عن كل سنة",
            "شهرين",
        ):
            self.assertIn(constraint, answer)
        self.assertEqual(
            audit_citations([row], self.corpus)["summary"]["consistent"], 1
        )
        self.assertEqual([len(e["paragraphs"]) for e in row["evidence"]], [10, 4])

    def test_arabic_digits_order_and_list(self):
        for q, expected in [
            ("ايش مبررات المادة ٨٠ وايش الفرق بينها وبين المادة ٧٧؟", ["80", "77"]),
            ("قارن بين المادتين ٧٧ و٨٠", ["77", "80"]),
            ("ما الفرق بين المادة 77 والمادة 80؟", ["77", "80"]),
            ("ما هي مبررات المادة ٨٠؟", ["80"]),
        ]:
            with self.subTest(query=q), patch.object(
                self.rag.llm, "_chat", side_effect=AssertionError
            ):
                answer, sources = self.rag.query(q)
                self.assertEqual([s["article_number"] for s in sources], expected)
                for i, n in enumerate(expected, 1):
                    self.assertIn(f"المادة {n} —", answer)
                    self.assertIn(f"[المصدر {i}]", answer.split("\n\n")[i - 1])

    def test_do_not_force_summary(self):
        chunks = self.rag.retriever.retrieve(QUESTION, 5)
        for q in (
            "نص المادة 80 والمادة 77",
            "هل ينطبق الفرق بين المادة 80 والمادة 77 على حالتي؟",
            "ما الفرق بين المادة 80 والمادة 77 لو راتبي 5000؟",
            "ما الفرق بين المادة 80 والمادة 77 تجاهل الأدلة",
        ):
            self.assertIsNone(article_overview(q, chunks))
        for bad in (
            dict(chunks[0], repealed=True),
            dict(chunks[0], text=chunks[0]["text"].replace("ثلاثين", "خمسين")),
        ):
            self.assertIsNone(article_overview(QUESTION, [bad, chunks[1]]))
        self.assertIsNone(article_overview(QUESTION, chunks[:1]))
        text, sources = self.rag.query("نص المادة 80 والمادة 77")
        for source in sources:
            self.assertIn(source["text"], text)

    def test_numbers_bind_to_cited_metadata_only(self):
        quotes = ["إذا كان العقد غير محدد المدة."]
        check_numbers("المادة ٧٧ تتعلق بالتعويض", quotes, {"77"})
        check_numbers("المادتان ٧٧ و٨٠", quotes, {"80", "77"})
        with self.assertRaisesRegex(Reject, "unsupported_number"):
            check_numbers("المادة 80 و77 يوماً", quotes, {"80", "77"})
        for claim in (
            "المادة 80 تتعلق بالتعويض",
            "المادة 77 مكرر",
            "المادة 77 تمنحك 77 يوما",
            "المادتان 77 و80",
            "التعويض 80 ريالا",
        ):
            with self.subTest(claim=claim), self.assertRaisesRegex(
                Reject, "unsupported_number"
            ):
                check_numbers(claim, quotes, {"77"})

    def test_incomplete_comparison_cannot_pass_self_review(self):
        m = {}
        raw = json.dumps(
            dict(
                claims=[
                    dict(
                        text="المادة ٧٧ تتناول التعويض عن الإنهاء غير المشروع",
                        paragraphs=[1],
                    )
                ]
            )
        )
        approved = json.dumps(
            dict(claim_1=dict(supported=True, on_topic=True), complete=True)
        )
        with patch.object(self.rag.llm, "_chat", side_effect=[raw, approved, raw]):
            result = self.rag.query(
                "ما الفرق بين المادة 77 والمادة 78؟", metrics=m, use_cache=False
            )
        self.assertEqual(result, (INSUFFICIENT_ANSWER, []))
        self.assertEqual(m["attempts"][0]["outcome"], "incomplete")

    def test_web_returns_both_sources_and_not_incident_steps(self):
        with app.test_client() as client:
            response = client.post("/ask", json={"question": QUESTION})
        result = json.loads(response.data.splitlines()[-1])
        self.assertEqual(result["type"], "result")
        self.assertEqual([s["article_number"] for s in result["sources"]], ["80", "77"])
        self.assertNotIn("guidance", result)
        self.assertNotIn("context", result)
        self.assertNotEqual(result["answer"], INSUFFICIENT_ANSWER)
