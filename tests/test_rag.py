import json, unittest, tempfile
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import faiss
import numpy as np
from src.rag import RAG
from src.evidence import Draft, bind, Reject, parse
from src.llm import INSUFFICIENT_ANSWER
from src.vector_store import FaissVectorStore
from src.retriever import references, fuse
from app.app import app, slots
from evaluation.benchmark import score


def read_test_index(path):
    # Python handles Unicode Windows paths. FAISS receives a binary stream.
    with path.open("rb") as stream:
        return faiss.read_index(faiss.PyCallbackIOReader(stream.read))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = RAG()
        cls.r = cls.engine.retriever

    def test_number(self):
        row = self.r.retrieve("نص المادة (٨٠)", 5)[0]
        self.assertEqual(row["id"], "article_82")
        self.assertEqual(row["sequence"], "المادة الثمانون:")

    def test_extra(self):
        self.assertEqual(references("المادتين ٧٩ و٨٠"), ["79", "80"])
        self.assertEqual(
            self.r.retrieve("المادة رقم ٧٩ مكرر", 5)[0]["id"], "article_81"
        )
        self.assertEqual(references("عملت 80 يوما"), [])

    def test_missing(self):
        self.assertEqual(self.engine.query("نص المادة 999"), (INSUFFICIENT_ANSWER, []))

    def test_repealed(self):
        self.assertTrue(self.r.retrieve("نص المادة 14", 5)[0]["repealed"])
        self.assertFalse(
            any(self.r.rows[i]["repealed"] for i in self.r.lexical("ملغاة"))
        )

    def test_cache(self):
        m = {}
        self.engine.query("نص المادة 98")
        self.engine.query("نص  المادة 98", metrics=m)
        self.assertTrue(m["cache_hit"])

    def test_concurrent(self):
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(self.engine.query, ["نص المادة ٨٠"] * 20))
        self.assertTrue(all(x[1][0]["article_number"] == "80" for x in results))

    def test_fusion(self):
        self.assertEqual(fuse([1, 2], [3, 2]), [2, 1, 3])

    def test_vectors(self):
        with tempfile.TemporaryDirectory() as d:
            for kind in ("flat", "hnsw"):
                p = Path(d) / "مؤشر.bin"
                v = np.eye(3, dtype=np.float32)
                FaissVectorStore(p).build([v[:2], v[2:]], kind)
                self.assertEqual(read_test_index(p).ntotal, 3)
                db = FaissVectorStore(p)
                self.assertEqual(db.search(v[1:2], 1)[1][0, 0], 1)
                with self.assertRaises(ValueError):
                    db.search(v, 1, 4)
                with self.assertRaises(ValueError):
                    db.save([])

    def test_hybrid(self):
        f = read_test_index(self.engine.settings.index_file)
        with patch.object(self.r, "embed", return_value=f.reconstruct_n(110, 1)):
            rows = self.r.retrieve("إجازة سنوية", 5, mode="hybrid")
        self.assertEqual(rows[0]["article_number"], "109")

    def test_citations(self):
        row = {"text": "عنوان\nالمهلة 5 أيام.", "sequence": "مثال"}

        def check(text, pid, quotes=False):
            draft = parse(
                Draft, json.dumps({"claims": [{"text": text, "paragraphs": [pid]}]})
            )
            return bind("كم المهلة؟", draft, [row], quotes)[0][0]

        self.assertEqual(check("المدة 5 أيام", 1), "المدة 5 أيام [المصدر 1]")
        self.assertEqual(check("المدة 5 أيام", 1, True), "المهلة 5 أيام. [المصدر 1]")
        for text, pid in [
            ("المدة 5 أيام", 2),
            ("المدة 8 أيام", 1),
            ("كم المهلة؟", 1),
            ("شرح مختصر ودقيق", 1),
        ]:
            with self.assertRaises(Reject):
                check(text, pid)

    def test_api(self):
        with app.test_client() as c:
            self.assertEqual(c.get("/").status_code, 200)
            for q in (None, 1, "", "x" * 1501):
                self.assertEqual(c.post("/ask", json={"question": q}).status_code, 400)
            result = c.post("/ask", json={"question": "نص المادة 80"})
            self.assertIn(
                "الثمانون", json.loads(result.data.splitlines()[-1])["answer"]
            )

    def test_busy(self):
        with slots, slots, app.test_client() as c:
            self.assertEqual(c.post("/ask", json={"question": "سؤال"}).status_code, 429)

    def test_metric(self):
        self.assertEqual(score(["1", "2"], ["3", "1"])["recall@5"], 0.5)

    def test_one_draft_and_verification_then_cache(self):
        model = RAG()
        row = model.retriever.rows[110]
        evidence = row["text"].splitlines()[1]
        vector = read_test_index(model.settings.index_file).reconstruct_n(110, 1)
        with patch.object(model.retriever, "embed", return_value=vector), patch.object(
            model.llm,
            "_chat",
            side_effect=[
                '{"claims":[{"text":"يستحق العامل إجازة سنوية","paragraphs":[1]}]}',
                '{"claim_1":{"supported":true,"on_topic":true},"complete":true}',
            ],
        ) as chat:
            m = {}
            text, sources = model.query("إجازة سنوية", metrics=m)
            self.assertEqual(sources[0]["evidence"], [evidence])
            self.assertIn("faiss_ms", m)
            model.query("إجازة سنوية")
            self.assertEqual(chat.call_count, 2)

    def test_every_vector(self):
        f = read_test_index(self.engine.settings.index_file)
        for i in range(f.ntotal):
            distance, ids = self.r.vector_store.search(
                f.reconstruct_n(i, 1), 1, len(self.r.rows)
            )
            self.assertAlmostEqual(distance[0, 0], 0, places=5)
            self.assertEqual(ids[0, 0], i)

    def test_cache_invalidation(self):
        with patch.object(self.engine, "signature", return_value=()):
            with self.assertRaises(RuntimeError):
                self.engine.query("نص المادة 80")
