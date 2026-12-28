import json
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from app.app import app
from evaluation.benchmark import run_case
from evaluation.disputes import ORIGINAL
from evaluation.independent import audit_citations
from src import procedures
from src.config import Settings
from src.evidence import Reject
from src.llm import INSUFFICIENT_ANSWER
from src.planned_retrieval import source_id
from src.query_plan import route, understand
from src.rag import RAG


def model_reply(topic="dismissal", request="steps", searches=None):
    return json.dumps(
        dict(
            topic=topic,
            request=request,
            searches=searches
            or ["التعويض عن الإنهاء غير المشروع", "التسوية الودية للخلافات العمالية"],
        ),
        ensure_ascii=False,
    )


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.engine = RAG()
        self.r = self.engine.retriever
        self.chat = patch.object(
            self.engine.llm, "_chat", return_value=model_reply()
        ).start()
        self.addCleanup(patch.stopall)

    def ask(self, q=ORIGINAL):
        timings = {}
        answer, sources = self.engine.query(q, metrics=timings, use_cache=False)
        return answer, [source_id(s) for s in sources], timings

    def test_pin_number_but_also_retrieve_steps_and_audit_each_citation(self):
        expected = ["77", "hrsd-settlement", "moj-filing"]
        with patch.object(self.r, "embed", side_effect=AssertionError):
            row = run_case(self.engine, "answers", ("topic", ORIGINAL, expected))
        self.assertEqual(row["found"], expected)
        self.assertEqual(row["stages"]["retrieved"], expected)
        self.assertEqual(row["stages"]["planner"], "llm")
        self.assertEqual(row["stages"]["search_routes"], ["number"])
        for term in (
            "إذا",
            "15 يومًا",
            "المتبقية",
            "أجر شهرين",
            "يثبت",
            "تعذّر الصلح",
            "ناجز",
        ):
            self.assertIn(term, row["answer"])
        corpus = {r["article_number"]: r["text"] for r in self.r.rows}
        corpus.update({k: g["text"] for k, g in procedures.load_guides().items()})
        self.assertEqual(audit_citations([row], corpus)["summary"]["consistent"], 1)
        self.assertEqual(self.chat.call_count, 1)
        self.assertEqual(json.loads(self.chat.call_args.args[0])["question"], ORIGINAL)

    def test_without_number_uses_hybrid_and_reranker(self):
        import faiss

        with self.engine.settings.index_file.open("rb") as f:
            vector = faiss.read_index(faiss.PyCallbackIOReader(f.read)).reconstruct_n(
                self.r.lookup["77"], 1
            )
        ce = Mock()
        ce.predict.side_effect = lambda pairs: [0.8] * len(pairs)
        with patch.object(self.r, "embed", return_value=vector) as embed, patch.object(
            self.r, "lexical", wraps=self.r.lexical
        ) as lexical, patch.object(self.r, "cross_encoder", ce):
            _, ids, m = self.ask("فصلوني تعسفي وش أسوي؟")
        self.assertEqual(ids, ["77", "hrsd-settlement", "moj-filing"])
        self.assertIn("hybrid", m["search_routes"])
        self.assertIn("غير مشروع", embed.call_args.args[0])
        self.assertTrue(lexical.called)
        self.assertEqual(ce.predict.call_count, 2)

    def test_general_decomposition_still_reviews_original_question(self):
        q = "وش شروط إجازة الحج وهل لي راتب وقتها؟"
        phrases = ["شروط إجازة الحج", "أجر إجازة الحج"]
        self.chat.return_value = model_reply("general", "other", phrases)
        rows = [self.r.rows[self.r.lookup[n]] for n in ["114", "109", "113"]]
        with patch(
            "src.planned_retrieval._rank", side_effect=[[r] for r in rows]
        ) as rank, patch.object(
            self.engine, "compose", return_value=(INSUFFICIENT_ANSWER, [])
        ) as compose:
            self.ask(q)
        self.assertEqual([call.args[1] for call in rank.call_args_list][:2], phrases)
        self.assertEqual(compose.call_args.args[:2], (q, rows))

    def test_never_uses_rewrite_as_law_or_as_a_number(self):
        for value in ("المادة 80", "صرف راتب 9000", "https://example.org/تعويض"):
            self.chat.return_value = model_reply(searches=[value])
            with self.assertRaises(Reject):
                understand(self.engine.llm, ORIGINAL)
        self.chat.return_value = model_reply(searches=["التسوية للمادة 77 من النظام"])
        self.assertNotIn("77", understand(self.engine.llm, ORIGINAL).searches[0])
        self.chat.return_value = model_reply(
            searches=["تستحق مبلغا مضمونا مهما كان العقد"]
        )
        self.assertNotIn("مضمونا", self.ask()[0])

    def test_model_down_or_bad_json_still_requires_real_evidence(self):
        for error in (ConnectionError(), Reject("bad"), TimeoutError()):
            self.chat.side_effect = error
            _, ids, m = self.ask()
            self.assertEqual(m["planner"], "fallback")
            self.assertEqual(ids, ["77", "hrsd-settlement", "moj-filing"])
        self.chat.side_effect = None
        self.chat.return_value = "{}"
        with patch.object(self.r, "embed", side_effect=ConnectionError()):
            _, ids, m = self.ask("فصلوني تعسفي وش أسوي؟")
        self.assertEqual(m["search_routes"], ["bm25"])
        self.assertEqual(ids[0], "77")

    def test_loss_of_guide_does_not_invent_steps_or_poison_cache(self):
        docs = json.loads(procedures.FILE.read_text(encoding="utf8"))
        docs[0]["source_url"] = "https://example.org"
        with patch("src.procedures.load_guides", return_value={}):
            body, sources = self.engine.query(ORIGINAL)
            self.assertEqual([source_id(s) for s in sources], ["77"])
            self.assertIn("تعذّر توثيق", body)
            self.assertNotIn("ناجز", body)
        self.assertFalse(self.engine.cache)
        with patch("src.procedures.FILE") as f:
            for data in [docs, [], "invalid", [docs[1], docs[1]]]:
                f.read_text.return_value = json.dumps(data)
                self.assertFalse(procedures.load_guides())
        self.assertEqual(len(self.ask()[1]), 3)

    def test_one_rewrite_cannot_displace_another_procedural_stage(self):
        for text in (
            "إجراءات التسوية الودية وفقاً للمادة 77 من نظام العمل السعودي",
            "إجراءات التسوية الودية لفصل غير مشروع وفق نظام العمل السعودي",
            "خطوات استخراج صحيفة الدعوى عبر ناجز",
        ):
            self.chat.return_value = model_reply(searches=[text])
            self.assertEqual(self.ask()[1], ["77", "hrsd-settlement", "moj-filing"])

    def test_changed_source_or_low_relevance(self):
        row = self.r.rows[self.r.lookup["77"]]
        for override in (
            dict(text=row["text"] + "!"),
            dict(repealed=True),
            dict(source_url="https://example.org"),
        ):
            with patch.dict(row, override):
                self.assertFalse(self.ask()[1])
        with patch.object(
            self.r, "cross_encoder", Mock(predict=Mock(return_value=[0.0, 0.99]))
        ):
            _, ids, metrics = self.ask()
            self.assertEqual(ids, ["77"])
            self.assertEqual(metrics["outcome"], "partial")

    def test_scope_and_conflicting_facts(self):
        for q in (
            "ما فصلوني، وش أسوي حسب المادة 77؟",
            "انا صاحب العمل فصلت العامل وش أسوي على المادة 77؟",
            "وش الإجراء إذا كان الفصل جزاءً تأديبيًا حسب المادة 77؟",
            "لم يتم فصلي، وش الإجراء على المادة 77؟",
        ):
            with self.subTest(q=q):
                _, ids, m = self.ask(q)
                self.assertFalse(ids)
                self.assertEqual(m["outcome"], "clarification")
        for q in (
            "نص المادة ٧٧",
            "اشرح المادة 109",
            "قارن المادة 80 والمادة 77",
            "كيف أطالب بحقي حسب المادة 999؟",
            "ضربت المدير العام ايش اسوي؟",
            "وش حقوقي إذا خلص عقدي؟",
        ):
            self.assertIsNone(route(q, self.engine.llm, {}))

    def test_compensation_only_and_procedure_only(self):
        self.chat.return_value = model_reply(request="compensation")
        self.assertEqual(self.ask("كم تعويض الفصل التعسفي حسب المادة 77؟")[1], ["77"])
        self.chat.return_value = model_reply("labor_claim", "steps")
        unrelated = route("كيف أرفع دعوى على جاري؟", self.engine.llm, {})
        self.assertFalse(unrelated.article or unrelated.procedures)
        self.assertEqual(
            self.ask("كيف أرفع دعوى عمالية؟")[1], ["hrsd-settlement", "moj-filing"]
        )
        self.chat.return_value = model_reply("discipline", "steps")
        self.assertEqual(
            self.ask("ما إجراءات التظلم من جزاء تأديبي حسب المادة ٧٢؟")[1], ["72"]
        )

    def test_web_and_follow_up(self):
        with app.test_client() as client, patch("app.app.rag_query", self.engine.query):

            def post(**data):
                return json.loads(client.post("/ask", json=data).data.splitlines()[-1])

            result = post(question=ORIGINAL)
            self.assertEqual(result["type"], "result")
            self.assertIn("نص المادة 72", result["options"])
            self.assertEqual(
                [s["article_number"] for s in result["sources"]], ["77", None, None]
            )
            for guide in result["sources"][1:]:
                self.assertEqual(guide["source_type"], "procedure")
                self.assertIn("gov.sa/", guide["source_url"])
            reply = post(question="نص المادة 72", context=result["context"])
            self.assertEqual(reply["sources"][0]["article_number"], "72")
            self.assertEqual(self.chat.call_count, 1)

    def test_quotes_only_does_not_present_guide_summaries_as_quotes(self):
        engine = RAG(replace(Settings.from_root(), quotes_only=True))
        with patch.object(engine.llm, "_chat", return_value=model_reply()):
            body, sources = engine.query(ORIGINAL)
        self.assertEqual(len(sources), 1)
        self.assertIn(sources[0]["text"], body)
        self.assertNotIn("ناجز", body)
