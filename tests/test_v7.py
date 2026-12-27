import json
import unittest
from unittest.mock import Mock, patch

from app.app import app, turns
from src.conversation import answer_turn
from src.rag import RAG


class TestConversation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = RAG()

    def turn(self, question, previous=None):
        state = previous.get("context") if previous else None
        with patch.object(
            self.rag.llm, "_chat", side_effect=AssertionError
        ), patch.object(self.rag.retriever, "embed", side_effect=AssertionError):
            return answer_turn(self.rag.query, question, state)

    def test_summary_uses_exact_source_and_separates_steps(self):
        r = self.turn("ضربت المدير العام ايش اعمل؟")
        (source,) = r["sources"]
        self.assertEqual((source["article_number"], source["clause_number"]), ("80", 1))
        self.assertIn("اعتراضه", r["answer"])
        self.assertIn("أثناء العمل أو بسببه", r["answer"])
        self.assertIn("[المصدر 1]", r["answer"])
        self.assertEqual(len(source["evidence"]), 2)
        for p in source["evidence"]:
            self.assertIn(p, source["text"])
            self.assertNotIn(p, r["answer"])
        self.assertEqual(len(r["guidance"]), 3)
        for step in r["guidance"]:
            self.assertNotIn(step, r["answer"])
            self.assertNotIn(step, source["text"])
        self.assertIn("أثناء العمل", r["prompt"])

    def test_guidance_requested_separately_and_cache_not_mutated(self):
        r = self.turn("ضربت مديري")
        self.assertFalse(r["guidance"])
        self.assertTrue(self.turn("وش أسوي؟", r)["guidance"])
        self.assertFalse(self.turn("ضربت مديري")["guidance"])
        self.assertNotIn("clause_number", self.rag.query("ضربت مديري")[1][0])

    def test_link_confirmed_without_inventing_cause(self):
        r = self.turn("ضربت المدير")
        for reply in (
            "نعم",
            "إيه",
            "أثناء الدوام",
            "نعم، في العمل",
            "خارج الدوام لكن بسبب العمل",
        ):
            with self.subTest(reply=reply):
                result = self.turn(reply, r)
                self.assertEqual(result["sources"][0]["article_number"], "80")
                self.assertFalse(result["prompt"])
                self.assertIn("بحسب توضيحك", result["answer"])

    def test_outside_time_and_cause_are_separate(self):
        r = self.turn("ضربت مديري وش أسوي؟")
        second = self.turn("خارج الدوام", r)
        self.assertFalse(second["sources"])
        self.assertIn("سبب", second["prompt"])
        yes = self.turn("نعم، بسبب العمل", second)
        self.assertTrue(yes["guidance"])
        self.assertEqual(yes["sources"][0]["clause_number"], 1)
        for phrase in ("لا", "لا، لسبب شخصي", "ما له علاقة بالعمل", "ما أدري"):
            with self.subTest(phrase=phrase):
                no = self.turn(phrase, second)
                self.assertFalse(no["sources"])
                self.assertNotIn("context", no)
                self.assertNotIn("guidance", no)

    def test_outside_in_original_question(self):
        r = self.turn("ضربت المدير خارج الدوام")
        self.assertIn("سبب", r["prompt"])
        self.assertTrue(self.turn("بسبب العمل", r)["sources"])
        self.assertFalse(
            self.turn("ضربت المدير خارج العمل ولا علاقة له بالعمل")["sources"]
        )
        r = self.turn("ضربت المدير خارج الدوام لكن بسبب العمل")
        self.assertEqual(r["sources"][0]["article_number"], "80")
        self.assertFalse(r["prompt"])

    def test_roles_require_clarification(self):
        r = self.turn("ضرب المدير")
        self.assertFalse(r["sources"])
        self.assertIn("من اعتدى", r["prompt"])
        for reply, n in [
            ("أنا اللي ضربته", "80"),
            ("هو ضربني", "81"),
            ("العامل ضرب المدير", "80"),
            ("المدير ضرب العامل", "81"),
        ]:
            self.assertEqual(self.turn(reply, r)["sources"][0]["article_number"], n)

    def test_correction_overrides_pending_context(self):
        r = self.turn("ضربت المدير وش اسوي")
        correction = self.turn("لا، المدير هو اللي ضربني", r)
        (source,) = correction["sources"]
        self.assertEqual((source["article_number"], source["clause_number"]), ("81", 4))
        self.assertIn("العنف", correction["answer"])
        self.assertFalse(correction["guidance"])
        self.assertFalse(correction["prompt"])
        for q in (
            "لا، ما ضربت المدير",
            "اتهمني أني ضربته",
            "المدير ضربني وضربته",
            "ضربت مديري حسب المادة 16",
            "ضربت المدير خارج الدوام كم عقوبة السجن؟",
        ):
            with self.subTest(q=q):
                result = self.turn(q, r)
                self.assertFalse(result["sources"])
                self.assertNotIn("guidance", result)

    def test_direct_text_follow_up_and_new_topic(self):
        r = self.turn("ضربت مديري")
        text = self.turn("اعرض نص المادة", r)
        self.assertIn(text["sources"][0]["text"], text["answer"])
        self.assertNotIn("guidance", text)
        other = self.turn("نص المادة 16", r)
        self.assertEqual(other["context"], dict(stage="article", article="16"))
        self.assertEqual(self.turn("نصها", other)["sources"][0]["article_number"], "16")
        self.assertFalse(self.turn("نعم", other)["sources"])

    def test_general_single_source_followup_retrieves_again(self):
        initial = self.turn("نص المادة 109")
        ask = Mock(return_value=("test", []))
        answer_turn(ask, "اشرحها باختصار", initial["context"])
        ask.assert_called_once_with("اشرح المادة 109 باختصار")
        ask.reset_mock()
        answer_turn(ask, "ما هي ساعات العمل؟", initial["context"])
        ask.assert_called_once_with("ما هي ساعات العمل؟")

    def test_no_guidance_on_missing_or_changed_evidence(self):
        result = self.turn("ضربت المدير")
        (source,) = result["sources"]
        changed = dict(
            source,
            text=source["text"].replace("تعويضه", "تعويضه بالكامل"),
            evidence=[
                p.replace("تعويضه", "تعويضه بالكامل") for p in source["evidence"]
            ],
        )
        for sources in (
            [],
            [changed],
            [dict(source, repealed=True)],
            [dict(source, evidence=[])],
            [dict(source, article_number="16")],
        ):
            answer = answer_turn(
                lambda q: ("original", sources), "ضربت المدير ايش اعمل؟"
            )
            self.assertEqual(answer, dict(answer="original", sources=sources))

    def test_quotes_only_preserves_original_answer(self):
        q = "ضربت المدير ايش اعمل؟"
        answer, sources = self.rag.query(q)
        self.assertEqual(
            answer_turn(self.rag.query, q, quotes_only=True),
            dict(answer=answer, sources=sources),
        )

    def test_short_reply_without_context_is_not_evidence(self):
        for q in ("نعم", "لا", "ما أدري"):
            self.assertFalse(self.turn(q)["sources"])

    def test_web_followup_signed_and_scoped(self):
        with app.test_client() as client:

            def post(q, **fields):
                response = client.post("/ask", json=dict(question=q, **fields))
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                self.assertNotIn("Set-Cookie", response.headers)
                result = json.loads(response.data.splitlines()[-1])
                self.assertEqual(result["type"], "result")
                return result

            initial = post("ضربت المدير العام ايش اعمل؟")
            token = initial["context"]
            self.assertEqual(
                turns.loads(token),
                dict(stage="link", actor="worker", article="80", actions=True),
            )
            self.assertFalse(post("نعم")["sources"])
            second = post("خارج الدوام", context=token)
            self.assertFalse(second["sources"])
            self.assertEqual(
                post("بسبب العمل", context=second["context"])["sources"][0][
                    "article_number"
                ],
                "80",
            )
            for bad in (token + "-invalid", {}, None, "x" * 513):
                response = client.post("/ask", json=dict(question="نعم", context=bad))
                self.assertEqual(response.status_code, 400)
            with patch(
                "itsdangerous.timed.TimestampSigner.get_timestamp", return_value=1
            ):
                expired = turns.dumps(dict(stage="roles"))
            self.assertEqual(
                client.post(
                    "/ask", json=dict(question="نعم", context=expired)
                ).status_code,
                400,
            )
