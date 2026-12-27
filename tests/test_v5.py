"""Regression cases use the supplied corpus and controlled model outputs."""

import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evaluation.benchmark import run_case, summarize
from evaluation.independent import audit_citations, evaluate
from evaluation.replay import replay
from src.config import Settings
from src.evidence import Draft, bind, parse, Reject
from src.llm import INSUFFICIENT_ANSWER
from src.ollama_client import pooled_client
from src.quantities import numbers_supported
from src.rag import RAG


def draft(*statements):
    return json.dumps(
        {"claims": [{"text": text, "paragraphs": [1]} for text in statements]}
    )


def review(*accepted, complete=True):
    return json.dumps(
        dict(
            complete=complete,
            **{
                f"claim_{i}": dict(supported=ok, on_topic=ok)
                for i, ok in enumerate(accepted, 1)
            },
        )
    )


def response(value, reason="stop"):
    return dict(message={"content": value}, done_reason=reason)


class TestV5(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = RAG()
        cls.catalog = {r["article_number"]: r for r in cls.engine.retriever.rows}

    def test_shared_pool(self):
        self.assertEqual(self.engine.settings.ollama_host, "http://127.0.0.1:11434")
        self.assertIs(self.engine.embedder.client, self.engine.llm.client)
        self.assertIs(self.engine.reviewer, self.engine.llm)
        with patch("src.ollama_client.Client") as client:
            pooled_client("http://localhost:11434", 90)
            self.assertFalse(client.call_args.kwargs["trust_env"])
            self.assertEqual(client.call_args.kwargs["limits"].keepalive_expiry, 90)
        with self.assertRaises(ValueError):
            pooled_client("http://localhost", 0)

    def test_truncation_gets_larger_budget(self):
        m = {}
        with patch.object(
            self.engine.llm.client,
            "chat",
            side_effect=[
                response('{"claims":[', "length"),
                response(draft("تعويض مهلة الإشعار")),
                response(review(True)),
            ],
        ) as chat:
            _, sources = self.engine.compose(
                "ما تعويض الإشعار؟", [self.catalog["76"]], m
            )
        self.assertTrue(sources)
        self.assertEqual(
            [x.kwargs["options"]["num_predict"] for x in chat.call_args_list[:2]],
            [256, 512],
        )
        self.assertEqual(m["attempts"][0]["outcome"], "truncated_draft")

    def test_truncation_respects_absolute_cap(self):
        m = {}
        with patch.object(self.engine.llm, "max_output_tokens", 300), patch.object(
            self.engine.llm.client,
            "chat",
            return_value=response(draft("نص مبتور"), "length"),
        ) as chat:
            self.assertEqual(
                self.engine.compose("ما التعويض؟", [self.catalog["76"]], m),
                (INSUFFICIENT_ANSWER, []),
            )
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(chat.call_args.kwargs["options"]["num_predict"], 300)
        self.assertEqual(m["outcome"], "truncated_draft")

    def test_ordinary_invalid_draft_does_not_expand(self):
        with patch.object(
            self.engine.llm, "_chat", side_effect=["{}", '{"claims":[]}']
        ) as chat:
            self.engine.compose("سؤال", [self.catalog["76"]], {})
        self.assertEqual(
            [c.kwargs["max_output_tokens"] for c in chat.call_args_list], [256, 256]
        )

    def test_arabic_quantities(self):
        for quote, statement in [
            (
                "(اثني عشر) أسبوعًا منها الأسابيع الستة التالية",
                "12 أسبوعا منها ٦ أسابيع",
            ),
            ("خلال واحد وعشرين يوماً", "خلال ٢١ يوما"),
            ("لثلاثة أشهر أو سنتين", "2 سنة"),
            ("خمسة أيام", "٥ أيام"),
            ("ثلاثون يومًا", "30 يوما"),
            ("لمدة ٩٠ يوما", "لمدة تسعين يوماً"),
            ("١٫٥ ساعة", "1.5 ساعة"),
        ]:
            with self.subTest(statement=statement):
                self.assertTrue(numbers_supported(statement, [quote]))
        actual = self.catalog["151"]
        bind(
            "كم مدة إجازة الوضع؟",
            parse(Draft, draft("المدة 12 أسبوعًا، منها 6 أسابيع إلزامية.")),
            [actual],
        )

    def test_reject_changed_quantities(self):
        for source, claim in [
            ("اثنا عشر أسبوعاً", "٢ أسبوعا"),
            ("(ستة) أسابيع", "ستة أشهر"),
            ("خمسة أيام", "أربعة أيام"),
            ("واحد وعشرين يوما", "20 يوما"),
            ("٧ أيام، ٤ أشهر", "4 أيام"),
            ("١٫٥ ساعة", "5 ساعات"),
            ("مائة وخمسة أيام", "5 أيام"),
            ("لا تقل عن واحد وعشرين يوماً", "لا تزيد عن 21 يوما"),
            (
                "لا تزيد في مجموعها على الساعة في اليوم الواحد",
                "تبلغ ساعة واحدة في اليوم",
            ),
        ]:
            with self.subTest(claim=claim):
                self.assertFalse(numbers_supported(claim, [source]))
        with self.assertRaisesRegex(Reject, "unsupported_number"):
            bind(
                "كم المدة؟",
                parse(Draft, draft("تبلغ 12 أسبوعا")),
                [self.catalog["154"]],
            )

    def test_bound_preserved(self):
        quote = self.catalog["154"]["text"]
        self.assertTrue(numbers_supported("لا تزيد على ساعة واحدة في اليوم", [quote]))
        self.assertFalse(numbers_supported("مدتها ١ ساعة", [quote]))

    def test_dedup_before_limit_and_verification(self):
        m = {}
        with patch.object(
            self.engine.llm,
            "_chat",
            side_effect=[draft("نص صحيح.", "نصّ صحيح", "نص مختلف"), review(True, True)],
        ) as chat:
            text, _ = self.engine.compose("سؤال", [self.catalog["83"]], m)
        self.assertEqual(len(text.splitlines()), 2)
        self.assertEqual(m["attempts"][0]["deduplicated"], 1)
        self.assertEqual(len(json.loads(chat.call_args.args[0])["claims"]), 2)

    def test_retained_only_must_pass_clean_review(self):
        for complete in (True, False):
            m = {}
            with patch.object(
                self.engine.llm,
                "_chat",
                side_effect=[
                    draft("نص مفيد", "جملة جانبية"),
                    review(True, False, complete=False),
                    draft("نص مفيد"),
                    review(True, complete=complete),
                ],
            ) as chat:
                text, src = self.engine.compose("سؤال", [self.catalog["62"]], m)
            self.assertEqual(chat.call_count, 4)
            self.assertTrue("جملة جانبية" not in text)
            self.assertEqual(bool(src), complete)
            self.assertEqual(m["attempts"][-1].get("recovered", 0), int(complete))

    def test_patch_can_repeat_preserved_claim_and_add_condition(self):
        m = {}
        with patch.object(
            self.engine.llm,
            "_chat",
            side_effect=[
                draft("نص مفيد", "تفصيل غير مؤيد"),
                review(True, False, complete=False),
                draft("نص مفيد", "شرط لازم"),
                review(True, True),
            ],
        ):
            text, _ = self.engine.compose("سؤال", [self.catalog["95"]], m)
        self.assertEqual(text.count("نص مفيد"), 1)
        self.assertIn("شرط لازم", text)
        self.assertNotIn("تفصيل غير مؤيد", text)
        self.assertEqual(m["attempts"][-1]["deduplicated"], 1)

    def test_filtered_same_rejection_still_stops(self):
        m = {}
        bad = draft("نص مفيد", "جملة جانبية")
        with patch.object(
            self.engine.llm,
            "_chat",
            side_effect=[bad, review(True, False, complete=False), bad],
        ) as chat:
            self.assertEqual(
                self.engine.compose("سؤال", [self.catalog["62"]], m),
                (INSUFFICIENT_ANSWER, []),
            )
        self.assertEqual(chat.call_count, 3)
        self.assertEqual(m["outcome"], "duplicate_retry")

    def test_filter_retains_whole_provisions(self):
        for q, ids in [
            ("حضرت للعمل ومنعني صاحب العمل، هل أستحق أجري؟", ["62", "157"]),
            ("ما التعويض عند عدم مراعاة مهلة الإشعار؟", ["76", "72"]),
            ("كيف يحدد الأجر إذا لم يذكر في العقد أو اللائحة؟", ["95", "76", "75"]),
            ("هل يحق للعاملة فترات رضاعة بعد إجازة الوضع؟", ["154", "151"]),
        ]:
            m = {}
            rows = [self.catalog[n] for n in ids]
            self.assertEqual(self.engine.planner.prepare(q, rows, m), rows[:1])
            self.assertEqual(m["planned_articles"], ids)
            self.assertLess(m["context_chars"], m["planned_chars"])

    def test_hybrid_considers_third_candidate(self):
        ids = ["61", "187", "62", "176", "157"]
        m = {"route": "hybrid"}
        self.engine.planner.prepare(
            "حضرت للعمل ومنعني صاحب العمل، هل أستحق أجري؟",
            [self.catalog[n] for n in ids],
            m,
            False,
        )
        self.assertIn("62", m["context_articles"])
        self.assertEqual(m["planned_articles"], ids[:3])

    def test_filter_protects_multi_and_explicit_requests(self):
        rows = [self.catalog[n] for n in ("84", "85", "86", "88")]
        for question, route in [
            ("ما مهلة الإشعار؟", "number"),
            ("كيف تحسب المكافأة وما نصيب المستقيل؟", "dense"),
        ]:
            self.assertEqual(
                self.engine.planner.prepare(question, rows, {"route": route}), rows
            )

    def test_different_reviewer_is_used(self):
        settings = replace(Settings.from_root(), review_model="review:local")
        client = Mock()
        client.list.return_value.models = [
            SimpleNamespace(model=settings.llm_model, digest="a"),
            SimpleNamespace(model=settings.review_model, digest="b"),
        ]
        client.chat.side_effect = [response(draft("نص مفيد")), response(review(True))]
        with patch("src.rag.pooled_client", return_value=client):
            engine = RAG(settings)
            row = run_case(engine, "answers", ("topic", "اشرح المادة 62", ["62"]))
        self.assertEqual(
            [x.kwargs["model"] for x in client.chat.call_args_list],
            [settings.llm_model, settings.review_model],
        )
        self.assertEqual(
            summarize([row])["topic"]["evaluation_source"], "independent_model"
        )
        self.assertEqual(engine.review_digest, "b")

    def test_reviewer_alias_rejected(self):
        settings = replace(Settings.from_root(), review_model="alias")
        client = Mock()
        client.list.return_value.models = [
            SimpleNamespace(model=name, digest="same")
            for name in (settings.llm_model, settings.review_model)
        ]
        with patch("src.rag.pooled_client", return_value=client), self.assertRaises(
            ValueError
        ):
            RAG(settings)
        client.chat.assert_not_called()

    def test_audit_excludes_reviewer_alias(self):
        report = dict(
            version=5,
            mode="answers",
            generator="writer",
            reviewer_digest="b",
            results=[],
        )
        judge = Mock(model="alias")
        judge.client.list.return_value.models = [
            SimpleNamespace(model="writer", digest="a"),
            SimpleNamespace(model="alias", digest="b"),
        ]
        with self.assertRaises(ValueError):
            evaluate(report, judge, {})
        judge._chat.assert_not_called()

    def test_audit_flags_edited_quote_and_marker(self):
        row = dict(
            group="topic",
            question="سؤال",
            found=["1"],
            gold=["1"],
            answer="نص [المصدر 2]",
            evidence=[dict(article="1", citation=2, paragraphs=["النص الأصلي"])],
        )
        corpus = {"1": "عنوان\nالنص الأصلي"}
        audit = audit_citations(
            [row, dict(row, found=[]), dict(row, answer="نص [المصدر 1]")], corpus
        )
        self.assertEqual(audit["summary"]["consistent"], 1)
        self.assertEqual(audit["summary"]["abstained"], 1)
        self.assertEqual(audit["failures"], ["سؤال"])
        self.assertEqual(
            audit_citations([row], {"1": "عنوان\nنص آخر"})["summary"]["consistent"], 0
        )

    def test_replay_counts_cut_off_json(self):
        report = dict(
            mode="answers",
            results=[dict(group="topic", raw=[{"draft": "{"}, {"draft": "{"}])],
        )
        stats = replay(self.engine, report)
        self.assertEqual(stats["invalid_pairs"], 1)
        self.assertEqual(stats["identical_claims"], 0)
