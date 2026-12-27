import json
import unittest
from unittest.mock import patch
from evaluation.connection import compare
from evaluation.benchmark import run_case, summarize
from src.rag import RAG
from src.llm import INSUFFICIENT_ANSWER, token_budget
from src.evidence import Reject, assess, verdict_schema
from src.embedding import OllamaEmbedding


def make_draft(*texts):
    return json.dumps({"claims": [{"text": text, "paragraphs": [1]} for text in texts]})


def verdict(*states, complete=True):
    return json.dumps(
        {
            **{
                f"claim_{i}": {"supported": v, "on_topic": v}
                for i, v in enumerate(states, 1)
            },
            "complete": complete,
        }
    )


D = make_draft("العبارة الأولى")
V = verdict(True)


class TestV4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = RAG()
        cls.rows = [cls.r.retriever.rows[110]]

    def test_exact_claim_keys(self):
        for n in (1, 2, 11, 12):
            schema = verdict_schema(n).model_json_schema()
            self.assertEqual(
                set(schema["required"]),
                {f"claim_{i+1}" for i in range(n)} | {"complete"},
            )
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(
                assess(verdict(*([True] * n)), [{}] * n, {}), list(range(n))
            )

    def test_malformed_fails_closed(self):
        for bad in (
            "{}",
            V.replace("claim_1", "claim_2"),
            verdict(True, True),
            V.replace("true", "1"),
            V.replace("{", '{"complete":false,', 1),
        ):
            with self.assertRaisesRegex(Reject, "invalid_verdict"):
                assess(bad, [{}], {})

    def test_reordered_ids(self):
        values = json.loads(verdict(True, False))
        result = assess(json.dumps(dict(reversed(list(values.items())))), [{}, {}], {})
        self.assertEqual(result, [0])

    def test_eleven_claims_twelve_verdicts(self):
        m = {}
        trace = []
        draft = make_draft(*[f"جواب {letter}" for letter in "abcdefghijk"])
        with patch.object(
            self.r.llm,
            "_chat",
            side_effect=[draft, verdict(*([True] * 12)), verdict(*([True] * 11))],
        ) as chat:
            text, _ = self.r.compose("ما هي الحالات؟", self.rows, m, trace)
            self.assertEqual(
                [c.kwargs["schema"].__name__ for c in chat.call_args_list],
                ["Draft", "Verdict", "Verdict"],
            )
            self.assertEqual(len(text.splitlines()), 11)
            self.assertEqual(len(trace), 1)
            self.assertIn("verdict_repair", trace[0])
            self.assertEqual(m["attempts"][0]["verification_retry"], "invalid_verdict")

    def test_two_bad_reviews(self):
        m = {}
        with patch.object(self.r.llm, "_chat", side_effect=[D, "{}", "{}"]) as chat:
            self.assertEqual(
                self.r.compose("سؤال", self.rows, m), (INSUFFICIENT_ANSWER, [])
            )
        self.assertEqual(chat.call_count, 3)
        self.assertEqual(m["outcome"], "invalid_verdict")

    def test_no_second_vote_on_valid_rejection(self):
        m = {}
        with patch.object(
            self.r.llm, "_chat", side_effect=[D, "{}", verdict(False)]
        ) as chat:
            self.assertEqual(
                self.r.compose("سؤال", self.rows, m), (INSUFFICIENT_ANSWER, [])
            )
        self.assertEqual(chat.call_count, 3)
        self.assertEqual(m["outcome"], "unsupported_claim")

    def test_targeted_patch(self):
        m = {}
        with patch.object(
            self.r.llm,
            "_chat",
            side_effect=[
                make_draft("النص الصحيح", "جملة جانبية"),
                verdict(True, False, complete=False),
                make_draft("شرط مؤثر"),
                verdict(True, True),
            ],
        ) as chat:
            text, _ = self.r.compose("سؤال", self.rows, m)
            correction = json.loads(chat.call_args_list[2].args[0])
            self.assertEqual(correction["claim_limit"], 1)
            self.assertEqual(
                correction["previous_rejection"]["preserved"][0]["text"], "النص الصحيح"
            )
            self.assertEqual(
                len(json.loads(chat.call_args_list[3].args[0])["claims"]), 2
            )
        self.assertIn("النص الصحيح", text)
        self.assertIn("شرط مؤثر", text)
        self.assertNotIn("جملة جانبية", text)

    def test_incomplete_patch_abstains(self):
        with patch.object(
            self.r.llm,
            "_chat",
            side_effect=[
                make_draft("النص الصحيح", "جملة جانبية"),
                verdict(True, False, complete=False),
                make_draft("شرط مؤثر"),
                verdict(True, True, complete=False),
            ],
        ):
            self.assertEqual(
                self.r.compose("سؤال", self.rows, {}), (INSUFFICIENT_ANSWER, [])
            )

    def test_budgets(self):
        self.assertLess(token_budget("focused", 1280), token_budget("list", 1280))
        self.assertEqual(token_budget("list", 200), 200)

    def test_tokens_and_retry_metrics(self):
        def response(value):
            return dict(
                message={"content": value},
                eval_count=80,
                eval_duration=2000000000,
                prompt_eval_count=10,
                done_reason="stop",
            )

        with patch.object(
            self.r.llm.client,
            "chat",
            side_effect=[response(D), response("{}"), response(V)],
        ):
            row = run_case(self.r, "answers", ("topic", "اشرح المادة 109", ["109"]))
        stats = summarize([row])["topic"]
        self.assertEqual(stats["verification_only_retries"], 1)
        self.assertEqual(stats["verdict_calls"]["n"], 2)
        self.assertEqual(stats["draft_calls"]["median_tokens_per_second"], 40)
        self.assertEqual(stats["draft_calls"]["output_tokens"], 80)
        self.assertEqual(stats["retries"], 0)

    def test_address_pair_order(self):
        calls = []
        clients = {k: OllamaEmbedding("mock", "http://localhost") for k in ("a", "b")}
        for k, c in clients.items():

            def embed(input, host=k, **kwargs):
                calls.append((host, input))
                return {"embeddings": [[1.0]]}

            c.client.embed = embed
        result = compare(clients, ["first", "second"])
        self.assertEqual(
            calls[2:],
            [("a", "first"), ("b", "first"), ("b", "second"), ("a", "second")],
        )
        self.assertEqual(result["summary"]["a"]["n"], 2)
