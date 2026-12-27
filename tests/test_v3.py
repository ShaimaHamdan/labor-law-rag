import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from src.context import intent, context_text
from src.rag import RAG
from src.evidence import check_text, Reject
from src.llm import INSUFFICIENT_ANSWER
from src.embedding import OllamaEmbedding, profile_embedding
from evaluation.independent import evaluate, check_models
from evaluation.replay import replay


def draft(*pairs):
    return json.dumps(
        {"claims": [{"text": text, "paragraphs": [pid]} for text, pid in pairs]}
    )


def verdict(support, related, complete=True):
    return json.dumps(
        {
            **{
                f"claim_{i}": dict(supported=a, on_topic=b)
                for i, (a, b) in enumerate(zip(support, related), 1)
            },
            "complete": complete,
        }
    )


class TestV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = RAG()
        r = cls.engine.retriever
        cls.by_id = {x["article_number"]: x for x in r.rows}

    def rows(self, *ids):
        return [self.by_id[i] for i in ids]

    def test_scope(self):
        self.assertEqual(intent("ما حالات انتهاء العقد؟"), "list")
        self.assertEqual(intent("كم مدة التجربة وهل تتكرر؟"), "multi")
        self.assertEqual(
            intent("هل يجوز فسخ العقد دون إشعار أو تعويض؟"), "alternatives"
        )
        self.assertEqual(intent("كم مدة الإجازة؟"), "focused")

    def test_rare_term(self):
        m = {}
        self.engine.planner.select(
            "ما شروط الاتفاق على عدم المنافسة؟",
            self.rows("76", "8", "41", "57", "77"),
            m,
        )
        self.assertEqual(m["lexical_addition"], "83")
        self.assertEqual(m["context_articles"][:2], ["76", "8"])

    def test_context(self):
        m = {}
        rows = self.rows("2", "1", "50", "51", "52")
        selected = self.engine.planner.select(
            "ما تعريف العامل في النظام؟", rows, m, False
        )
        self.assertEqual(len(selected), 2)
        self.assertLess(m["context_chars"], m["candidate_chars"])
        self.assertIn("العامل:", context_text(selected[0]))
        self.assertNotIn("context_lines", rows[0])
        self.assertEqual(selected[0]["text"], rows[0]["text"])

    def test_preserve_explicit_articles(self):
        rows = self.rows("2", "84", "85", "77")
        self.assertEqual(
            self.engine.planner.select("ما تعريف العامل؟", rows, {"route": "number"}),
            rows,
        )

    def test_filter_and_rebuild(self):
        m = {}
        data = draft(
            ("فترة الرضاعة تحسب ضمن ساعات العمل.", 1), ("تفصيل لا يخص السؤال", 2)
        )
        with patch.object(
            self.engine.llm,
            "_chat",
            side_effect=[data, verdict([True, True], [True, False])],
        ) as chat:
            text, src = self.engine.compose(
                "هل يحق للعاملة فترات رضاعة؟", self.rows("154", "151"), m
            )
        self.assertEqual(chat.call_count, 2)
        self.assertNotIn("تفصيل", text)
        self.assertEqual([x["article_number"] for x in src], ["154"])
        self.assertEqual(m["attempts"][0]["dropped"], [2])

    def test_no_partial_if_condition_lost(self):
        m = {}
        data = draft(("يحق للعامل الأجر", 1), ("عبارة إضافية", 2))
        with patch.object(
            self.engine.llm,
            "_chat",
            side_effect=[
                data,
                verdict([True, False], [True, True], False),
                '{"claims":[]}',
            ],
        ) as chat:
            text, src = self.engine.compose("هل أستحق أجري؟", self.rows("62", "118"), m)
        self.assertFalse(src)
        self.assertEqual(text, INSUFFICIENT_ANSWER)
        prompt = json.loads(chat.call_args_list[2].args[0])
        self.assertEqual(prompt["previous_rejection"]["unsupported"], [2])
        self.assertEqual(m["attempts"][0]["outcome"], "incomplete")

    def test_duplicate_before_verification(self):
        m = {}
        a = ("ادعاء أول", 1)
        b = ("ادعاء آخر", 2)
        with patch.object(
            self.engine.llm,
            "_chat",
            side_effect=[
                draft(a, b),
                verdict([False, False], [True, True]),
                draft(b, ("ادعاء أول.", 2)),
            ],
        ) as chat:
            res = self.engine.compose("سؤال", self.rows("62", "118"), m)
        self.assertEqual(chat.call_count, 3)
        self.assertEqual(res, (INSUFFICIENT_ANSWER, []))
        self.assertEqual(m["outcome"], "duplicate_retry")

    def test_different_answer_can_pass(self):
        m = {}
        with patch.object(
            self.engine.llm,
            "_chat",
            side_effect=[
                draft(("عبارة خاطئة", 1)),
                verdict([False], [True]),
                draft(("رد مصحح", 1)),
                verdict([True], [True]),
            ],
        ):
            text, src = self.engine.compose("سؤال", self.rows("62"), m)
        self.assertIn("مصحح", text)
        self.assertEqual(m["outcome"], "accepted")

    def test_guard_occasion(self):
        with self.assertRaisesRegex(Reject, "different_occasion"):
            check_text("كم إجازة الزواج؟", "تمنح عند الزواج أو وفاة الزوج")
        check_text("ما الفرق بين إجازة الزواج والوفاة؟", "تختلف إجازة الوفاة عن الزواج")

    def test_duration_units(self):
        embedder = OllamaEmbedding("test", "http://localhost")
        embedder.client = Mock()
        embedder.client.embed.return_value = {
            "embeddings": [[1.0]],
            "load_duration": 2500000,
            "total_duration": 8000000,
            "prompt_eval_count": 18,
        }
        a = {}
        b = {}
        with profile_embedding(a):
            embedder.embed("نص")
        with profile_embedding(b):
            pass
        self.assertEqual(a["embedding_profile"]["load_ms"], 2.5)
        self.assertEqual(a["embedding_profile"]["total_ms"], 8)
        self.assertEqual(a["embedding_profile"]["prompt_tokens"], 18)
        self.assertFalse(a["embedding_profile"]["cache_hit"])
        self.assertTrue(b["embedding_profile"]["cache_hit"])

    def test_reject_judge_alias(self):
        models = [SimpleNamespace(model=x, digest="same") for x in ["a", "b"]]
        with self.assertRaises(ValueError):
            check_models("a", "b", models)
        with self.assertRaises(ValueError):
            check_models("a", "c", models)

    def test_blind_review(self):
        judge = Mock(model="judge")
        judge.client.list.return_value.models = [
            SimpleNamespace(model=x, digest=x) for x in ("generator", "judge")
        ]
        judge._chat.return_value = json.dumps(
            dict(faithful=True, relevant=False, complete=False, reason="extra")
        )
        row = dict(
            question="سؤال",
            group="topic",
            gold=["62"],
            answer="جواب",
            found=["62"],
            evidence=[],
            raw=["private draft"],
            stages={"outcome": "accepted"},
        )
        report = dict(
            version=3,
            mode="answers",
            generator="generator",
            results=[row, dict(row, found=[])],
        )
        stats = evaluate(report, judge, {"62": "نص"})["summary"]
        self.assertEqual(stats["abstentions"], 1)
        self.assertEqual(stats["relevant"], 0)
        self.assertNotIn("private draft", judge._chat.call_args.args[0])
        self.assertNotIn("accepted", judge._chat.call_args.args[0])

    def test_replay(self):
        x = dict(
            group="topic",
            question="ما شروط عدم المنافسة؟",
            found=["76", "8", "41", "57", "77"],
            gold=["83"],
        )
        metrics = replay(self.engine, dict(mode="dense", results=[x]))
        self.assertEqual(metrics["all_references_before"], 0)
        self.assertEqual(metrics["all_references_after"], 1)
