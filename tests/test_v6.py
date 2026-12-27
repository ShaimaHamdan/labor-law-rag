import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from app.app import app
from evaluation.adversarial import article_80_probe, evaluate
from src.arabic import analyze, incident_evidence
from src.config import Settings
from src.evidence import Draft, Reject, bind, verify_entailment
from src.llm import INSUFFICIENT_ANSWER
from src.local_models import install
from src.rag import RAG


def draft(statement, pid=1):
    return Draft.model_validate({"claims": [{"text": statement, "paragraphs": [pid]}]})


class TestV6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = RAG()
        cls.by_id = {row["article_number"]: row for row in cls.rag.retriever.rows}

    def test_dialect_preserves_negation(self):
        for q, term, category in [
            ("وش أسوي إذا ما نزل راتبي؟", "الأجر", "wages"),
            ("وش أسوي لو فصلوني؟", "فصل العامل", "termination"),
            ("ايش مدة اجازتي؟", "الإجازة", "leave"),
            ("شلون أعرف ساعات دوامي؟", "وقت العمل", "working_time"),
        ]:
            result = analyze(q)
            self.assertIn(term, result.search)
            self.assertEqual(result.intent, category)
        self.assertIn("ما نزل", analyze("ما نزل راتبي").search)

    def test_rewrite_used_for_search_only(self):
        q = "وش يصير لو فصلوني؟"
        with patch.object(
            self.rag.retriever, "embed", side_effect=RuntimeError("mock")
        ) as embed:
            with self.assertRaisesRegex(RuntimeError, "mock"):
                self.rag.retriever.retrieve(q, 5)
        self.assertEqual(embed.call_args.args[0], analyze(q).search)
        with patch.object(self.rag.llm, "_chat", return_value="{}") as call:
            self.rag.llm.generate_answer(q, [self.by_id["80"]])
        self.assertEqual(json.loads(call.call_args.args[0])["question"], q)

    def test_adversarial_cases_no_ollama(self):
        with patch.object(
            self.rag.llm, "_chat", side_effect=AssertionError
        ), patch.object(self.rag.retriever, "embed", side_effect=AssertionError):
            results = evaluate(self.rag)
        self.assertGreaterEqual(results["total"], 40)
        self.assertEqual([r for r in results["results"] if not r["passed"]], [])
        self.assertIsNone(results["nli_probe"])

    def test_exact_user_report_is_rejected(self):
        statement = "إذا ضرب المدير العام، فإن الشخص الذي يقوم بأعمال المدير أو صاحب العمل نفسه يُعتبر مديراً مسؤولاً عن المنشأة."
        with self.assertRaisesRegex(Reject, "unsupported_event"):
            bind("ضربت المدير العام ايش اعمل؟", draft(statement, 3), [self.by_id["16"]])

    def test_reversed_event_rejected_at_binding(self):
        with self.assertRaisesRegex(Reject, "unsupported_event"):
            bind("سؤال", draft("المدير ضرب الموظف", 2), [self.by_id["80"]])

    def test_list_clause_keeps_its_header(self):
        row = self.by_id["74"]
        heading, clause = row["text"].splitlines()[1:3]
        (_, sources), audit = bind(
            "متى ينتهي العقد؟", draft("ينتهي العقد باتفاق الطرفين كتابة", 2), [row]
        )
        self.assertEqual(sources[0]["evidence"], [heading, clause])
        self.assertEqual(audit[0]["evidence"], [heading, clause])

    def test_provision_must_include_all_conditions(self):
        row = self.by_id["80"]
        for phrase in ("أثناء العمل أو بسببه", "معارضته"):
            changed = dict(row, text=row["text"].replace(phrase, ""))
            self.assertFalse(incident_evidence(changed, "worker"))
        self.assertFalse(incident_evidence(dict(row, repealed=True), "worker"))
        self.assertFalse(incident_evidence(row, "manager"))

    def test_never_select_by_id(self):
        row = dict(self.by_id["16"], article_number="80")
        self.assertFalse(incident_evidence(row, "worker"))
        row = dict(self.by_id["80"], article_number="999")
        self.assertTrue(incident_evidence(row, "worker"))

    def test_bad_evidence_no_llm_fallback(self):
        with patch.object(self.rag.llm, "_chat", side_effect=AssertionError):
            text, src = self.rag.compose("ضربت المدير", [self.by_id["16"]], {})
        self.assertEqual((text, src), (INSUFFICIENT_ANSWER, []))

    def test_verbatim_provision_and_intro(self):
        text, src = self.rag.query("ضربت المدير العام ايش اعمل؟", use_cache=False)
        self.assertIn("هل وقع الاعتداء أثناء العمل أو بسببه؟", text)
        self.assertIn("معارضته", text)
        self.assertNotIn("المنشأة", text)
        self.assertEqual([s["article_number"] for s in src], ["80"])
        for line in src[0]["evidence"]:
            self.assertIn(line, text)
            self.assertIn(line, self.by_id["80"]["text"])

    def test_reversed_role_not_shared_in_cache(self):
        for q, n in [
            ("ضربني المدير", "81"),
            ("ضربت المدير", "80"),
            ("ضربني المدير", "81"),
        ]:
            self.assertEqual(self.rag.query(q)[1][0]["article_number"], n)

    def test_web_uses_correct_citation(self):
        with app.test_client() as client:
            for q, n in [
                ("ضربت المدير العام ايش اعمل؟", "80"),
                ("المدير العام ضربني", "81"),
            ]:
                response = client.post("/ask", json={"question": q})
                last = json.loads(response.data.splitlines()[-1])
                self.assertEqual(last["type"], "result")
                self.assertEqual(last["sources"][0]["article_number"], n)
                self.assertEqual(len(last["sources"][0]["evidence"]), 2)
                self.assertIn("[المصدر 1]", last["answer"])

    def test_wrong_top_score_cannot_invert_roles(self):
        model = Mock()
        model.predict.side_effect = lambda pairs: [
            0.2 if "من العامل اعتداء" in doc else 0.99 for q, doc in pairs
        ]
        with patch.object(self.rag.retriever, "cross_encoder", model):
            _, src = self.rag.query("ضربت المدير", use_cache=False)
        self.assertEqual(src[0]["article_number"], "80")
        self.assertIn("اعتداء العامل", model.predict.call_args.args[0][0][0])

    def test_low_confidence_abstains(self):
        for q in ["ضربت المدير", "سؤال"]:
            m = {}
            model = Mock()
            model.predict.side_effect = lambda pairs: [0.001 for p in pairs]
            with patch.object(self.rag.retriever, "cross_encoder", model), patch.object(
                self.rag.llm, "_chat", side_effect=AssertionError
            ):
                if q == "سؤال":
                    m["route"] = "dense"
                    rows = self.rag.prepare_context(q, [self.by_id["16"]], m)
                    result = self.rag.compose(q, rows, m)
                else:
                    result = self.rag.query(q, metrics=m, use_cache=False)
            self.assertEqual(result, (INSUFFICIENT_ANSWER, []))
            self.assertEqual(m["low_confidence"], "relevance")

    def test_ranked_results_and_number_bypass(self):
        model = Mock()
        model.predict.return_value = [0.2, 0.9]
        rows = [self.by_id["16"], self.by_id["80"]]
        with patch.object(self.rag.retriever, "cross_encoder", model):
            output = self.rag.prepare_context("سؤال", rows, {"route": "dense"})
            self.assertEqual(output, rows[::-1])
            self.assertEqual(
                self.rag.prepare_context("المادتين 16 و80", rows, {"route": "number"}),
                rows,
            )
        model.predict.assert_called_once()

    def test_invalid_thresholds_and_scores(self):
        for v in (-0.1, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                replace(Settings.from_root(), min_relevance=v)
            with self.assertRaises(ValueError):
                replace(Settings.from_root(), min_entailment=v)
            with self.assertRaises(Reject):
                verify_entailment(
                    Mock(entailment=Mock(return_value=v)),
                    [{"statement": "لا", "evidence": ["نعم"]}],
                    0.5,
                    {},
                )

    def test_nli_veto_even_if_review_passed(self):
        model = Mock()
        model.entailment.return_value = 0.1
        m = {}
        raw = draft("تسري القاعدة على جميع الحالات").model_dump_json()
        approved = json.dumps(
            dict(claim_1=dict(supported=True, on_topic=True), complete=True)
        )
        with patch.object(self.rag, "nli", model), patch.object(
            self.rag.llm, "_chat", side_effect=[raw, approved, raw]
        ):
            result = self.rag.compose("سؤال", [self.by_id["16"]], m)
        self.assertEqual(result, (INSUFFICIENT_ANSWER, []))
        self.assertEqual(m["attempts"][0]["outcome"], "not_entailed")
        model.entailment.assert_called_once_with(
            self.by_id["16"]["text"].splitlines()[1], "تسري القاعدة على جميع الحالات"
        )

    def test_nli_cutoff_uses_unrounded_scores(self):
        threshold = self.rag.settings.min_entailment
        self.assertEqual(threshold, 0.5)
        audit = [
            dict(
                statement="العامل اعتدى على المدير.",
                evidence=["اعتدى العامل على المدير أثناء العمل."],
            )
        ]
        model = Mock()
        for score in (0.4517902135848999, 0.49999999):
            with self.subTest(score=score), self.assertRaisesRegex(
                Reject, "not_entailed"
            ):
                model.entailment.return_value = score
                verify_entailment(model, audit, threshold, {})
        model.entailment.return_value = threshold
        record = {}
        verify_entailment(model, audit, threshold, record)
        self.assertEqual(record["entailment_scores"], [threshold])

    def test_nli_uses_citations_only(self):
        model = Mock()
        model.entailment.return_value = 0.92
        audit = [
            dict(statement="عبارة", evidence=["أصل الدليل"]),
            dict(statement="مطابق", evidence=["مطابق"]),
        ]
        m = {}
        verify_entailment(model, audit, 0.5, m)
        self.assertEqual(m["entailment_scores"], [0.92, None])
        model.entailment.assert_called_once_with("أصل الدليل", "عبارة")

    def test_incomplete_download_never_activates_models(self):
        with tempfile.TemporaryDirectory() as d, patch(
            "src.local_models.httpx.stream"
        ) as stream:
            stream.return_value.__enter__.return_value.iter_bytes.return_value = [
                b"truncated"
            ]
            with patch("src.local_models.print"), self.assertRaisesRegex(
                ValueError, "checksum"
            ):
                install(Path(d))
            self.assertFalse((Path(d) / "READY").exists())
            self.assertEqual(list((Path(d) / "ce").iterdir()), [])

    def test_installed_model_smoke(self):
        settings = Settings.for_app()
        if settings.models_dir is None:
            self.skipTest("Install V6 model files for live inference")
        engine = RAG(settings)
        q = "ضربت المدير العام ايش اعمل؟"
        m = {}
        answer, sources = engine.query(q, metrics=m, use_cache=False)
        self.assertEqual(m["outcome"], "verified_excerpt")
        self.assertEqual([s["article_number"] for s in sources], ["80"])
        self.assertIn(self.by_id["80"]["text"].splitlines()[2], answer)
        self.assertGreater(m["relevance_scores"]["80"], m["relevance_scores"]["16"])
        quote = self.by_id["16"]["text"].splitlines()[3]
        wrong = "إذا ضرب المدير العام، فإن الشخص الذي يقوم بأعمال المدير أو صاحب العمل نفسه يُعتبر مديراً مسؤولاً عن المنشأة."
        self.assertLess(engine.nli.entailment(quote, wrong), settings.min_entailment)
        # Use a clear positive and its negation for the live model check.
        premise = "اعتدى العامل على المدير أثناء العمل."
        positive = engine.nli.entailment(premise, "العامل اعتدى على المدير.")
        negative = engine.nli.entailment(premise, "لم يعتد العامل على المدير.")
        self.assertGreater(positive, settings.min_entailment)
        self.assertLess(negative, settings.min_entailment)
        # Quantized runtimes can disagree about this harder paraphrase.
        corpus = {n: row["text"] for n, row in self.by_id.items()}
        probe = article_80_probe(engine, corpus)
        denial = engine.nli.entailment(
            corpus["80"].splitlines()[2], "لم يرد أي ذكر للاعتداء في النص."
        )
        self.assertGreater(probe["score"], denial)
        self.assertEqual(
            probe["meets_threshold"], probe["score"] >= settings.min_entailment
        )
        self.assertEqual(engine.nli.entailment("نص طويل " * 800, wrong), 0.0)
