import json
import unittest
from unittest.mock import patch
import httpx
import numpy as np
from ollama import Client
from src.rag import RAG
from src.llm import INSUFFICIENT_ANSWER
from src.evidence import Reject, check_text, bind, parse, Draft
from evaluation.benchmark import benchmark, run_case, summarize

Q = "كم يوم إجازة سنوية أستحق؟"
D = json.dumps(
    {
        "claims": [
            {
                "text": "يستحق العامل إجازة سنوية لا تقل عن واحد وعشرين يوماً",
                "paragraphs": [1],
            }
        ]
    }
)
V = json.dumps({"claim_1": {"supported": True, "on_topic": True}, "complete": True})


class V2Tests(unittest.TestCase):
    def setUp(self):
        self.rag = RAG()
        self.rows = [self.rag.retriever.rows[110]]

    def test_structured_http(self):
        requests = []

        def respond(req):
            body = json.loads(req.content)
            requests.append(body)
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": D if len(requests) == 1 else V,
                    }
                },
            )

        self.rag.llm.client = Client(
            host="http://localhost:11434",
            transport=httpx.MockTransport(respond),
            trust_env=False,
        )
        result, sources = self.rag.compose(Q, self.rows, {})
        self.assertEqual(sources[0]["evidence"], [self.rows[0]["text"].splitlines()[1]])
        self.assertIn("المصدر 1", result)
        self.assertEqual([x["format"]["title"] for x in requests], ["Draft", "Verdict"])
        self.assertEqual(requests[0]["messages"][0]["role"], "system")
        self.assertNotIn("شرح مختصر ودقيق", requests[0]["messages"][0]["content"])

    def test_retry_invalid(self):
        m = {}
        trace = []
        with patch.object(self.rag.llm, "_chat", side_effect=["{}", D, V]) as chat:
            result = self.rag.compose(Q, self.rows, m, trace)
            self.assertEqual(chat.call_count, 3)
            self.assertIn("invalid_draft", chat.call_args_list[1].args[0])
        self.assertEqual(len(trace), 2)
        self.assertNotIn("draft", m["attempts"][1])
        self.assertEqual(m["outcome"], "accepted")
        self.assertTrue(result[1])

    def test_reject_wrong_evidence(self):
        for reason, bad in [
            ("unsupported_claim", V.replace("true", "false", 1)),
            (
                "irrelevant",
                json.dumps(
                    dict(claim_1=dict(supported=True, on_topic=False), complete=True)
                ),
            ),
            (
                "incomplete",
                json.dumps(
                    dict(claim_1=dict(supported=True, on_topic=True), complete=False)
                ),
            ),
        ]:
            m = {}
            with patch.object(
                self.rag.llm, "_chat", side_effect=[D, bad, D, bad]
            ) as chat:
                self.assertEqual(
                    self.rag.compose(Q, self.rows, m), (INSUFFICIENT_ANSWER, [])
                )
                self.assertEqual(chat.call_count, 3)
            self.assertEqual(m["attempts"][0]["outcome"], reason)
            self.assertEqual(m["outcome"], "duplicate_retry")

    def test_no_forced_answer(self):
        m = {}
        with patch.object(self.rag.llm, "_chat", return_value='{"claims":[]}') as chat:
            self.assertEqual(
                self.rag.compose(Q, self.rows, m), (INSUFFICIENT_ANSWER, [])
            )
            chat.assert_called_once()
        self.assertEqual(m["outcome"], "model_abstention")

    def test_no_results(self):
        m = {}
        self.rag.query("المادة 999", metrics=m)
        self.assertEqual(m["outcome"], "no_results")

    def test_copy(self):
        for invalid in [
            Q,
            Q[:-1],
            "شرح مختصر ودقيق",
            "شرح مختصر ودقيق عن المسألة",
            Q + " إجازة سنوية",
        ]:
            with self.assertRaises(Reject):
                check_text(Q, invalid)
        check_text("إجازة سنوية", "يستحق العامل إجازة سنوية")

    def test_fail_closed(self):
        for bad in [
            D.replace("[1]", "[0]"),
            D.replace("[1]", "[true]"),
            D.replace("[1]", '["1"]'),
            D.replace("[1]", "[999]"),
            D.replace("[1]", "[]"),
        ]:
            with self.assertRaises(Reject):
                bind(Q, parse(Draft, bad), self.rows)

    def test_two_sources(self):
        second = self.rag.retriever.rows[111]
        pid = len([x for x in self.rows[0]["text"].splitlines()[1:] if x.strip()]) + 1
        draft = parse(Draft, D.replace("[1]", f"[1,{pid}]"))
        (text, sources), audit = bind(Q, draft, self.rows + [second])
        self.assertEqual(len(sources), 2)
        self.assertIn("[المصدر 2]", text)
        self.assertEqual(len(audit[0]["evidence"]), 2)

    def test_route(self):
        r = self.rag.retriever
        m = {}
        with patch.object(
            r, "embed", return_value=np.zeros((1, 1024), dtype="float32")
        ), patch.object(r, "lexical", wraps=r.lexical) as lex:
            r.retrieve(Q, 5, metrics=m)
            lex.assert_not_called()
            self.assertEqual(m["route"], "dense")
            r.max_distance = 0
            r.retrieve(Q, 5, metrics=m)
            self.assertEqual(m["route"], "hybrid_fallback")
            lex.assert_called_once()
            r.retrieve("المادة 80", 5, metrics=m)
            self.assertEqual(m["route"], "number")

    def test_answer_metrics(self):
        def retrieved(*args, metrics, **kwargs):
            metrics["route"] = "dense"
            return self.rows

        with patch.object(
            self.rag.retriever, "retrieve", side_effect=retrieved
        ), patch.object(self.rag.llm, "_chat", side_effect=[D, V, '{"claims":[]}']):
            a, b = [
                run_case(self.rag, "answers", ("topic", Q, ["109"]), save_raw=i == 0)
                for i in range(2)
            ]
        self.assertNotIn("raw", b)
        self.assertIn("draft", a["raw"][0])
        stats = summarize([a, b])["topic"]
        self.assertEqual(stats["retrieval"]["hit@1"], 1)
        self.assertEqual(stats["hit@1"], 0.5)
        self.assertEqual(stats["judged_drafts"], 1)
        self.assertEqual(stats["faithfulness"], 1)
        self.assertEqual(stats["outcomes"]["model_abstention"], 1)

    def test_suite_no_network(self):
        with patch.object(
            self.rag.llm.client, "ps", side_effect=RuntimeError
        ), patch.object(
            self.rag.llm, "_chat", return_value='{"claims":[]}'
        ), patch.object(
            self.rag.retriever, "embed"
        ) as emb:
            emb.return_value = np.zeros((1, 1024), dtype="float32")
            report = benchmark("answers", self.rag)
        self.assertEqual(len(report["results"]), 325)
        self.assertEqual(report["summary"]["number"]["precision@1"], 1)
        self.assertEqual(report["summary"]["negative"]["correct_abstention"], 1)
        self.assertEqual(report["summary"]["topic"]["correct_abstention"], 0)
        self.assertIsNone(report["summary"]["topic"]["faithfulness"])
        self.assertIn("warm_call_ms", report["startup"])
        self.assertNotIn("raw", report["results"][0])

    def test_quick_cases(self):
        from evaluation.benchmark import quick_cases
        from collections import Counter

        self.assertEqual(
            Counter(x[0] for x in quick_cases()),
            {"topic": 10, "negative": 2, "number": 2},
        )

    def test_rejected_answer_is_not_cached(self):
        with patch.object(self.rag.llm, "_chat", return_value='{"claims":[]}') as chat:
            for _ in range(2):
                self.rag.query("اشرح المادة 109")
            self.assertEqual(chat.call_count, 2)
