import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from contextlib import contextmanager

from rank_bm25 import BM25Okapi
from .embedding import profile_embedding
from .arabic import analyze, fold, incident_evidence
from . import settlement

TITLES = json.loads(
    Path(__file__).with_name("article_numbers.json").read_text(encoding="utf8")
)
REF = re.compile(
    r"(?:الماد(?:ة|ه|تين|تان)|ماد[ةه])\s*(?:رقم\s*)?[(（]?\s*(\d+)\s*[)）]?\s*(مكرر)?"
)
MORE = re.compile(r"\s*(?:و|،|,)\s*[(]?\s*(\d+)\s*[)]?\s*(مكرر)?")
STOP = set("من في علي الي ما كم كيف هل متي اذا و عن ان او لي نظام العمل الماده".split())


def clean(s):
    return fold(s)


def terms(s):
    words = re.findall(r"[\w]+", clean(s).lower())
    return [
        w
        for w in (re.sub(r"^و?ال(?=.{3})", "", word) for word in words)
        if w not in STOP and len(w) > 1
    ]


def article_matches(q):
    """Yield article labels and their spans in an already normalized string."""
    for m in REF.finditer(q):
        while m:
            yield str(int(m[1])) + (" مكرر" if m[2] else ""), m.span(1)
            m = MORE.match(q, m.end())


def references(query):
    return list(dict.fromkeys(n for n, _ in article_matches(clean(query))))


@contextmanager
def timed(metrics, name):
    start = perf_counter()
    try:
        yield
    finally:
        metrics[name] = round((perf_counter() - start) * 1000, 3)


def fuse(*rankings):
    scores = Counter()
    for ids in rankings:
        for rank, i in enumerate(ids, 1):
            scores[i] += 1 / (60 + rank)
    return [i for i, _ in scores.most_common()]


class Retriever:
    def __init__(
        self,
        vector_store,
        metadata_loader,
        embedder,
        query_normalizer,
        selector,
        candidate_k=15,
    ):
        self.vector_store = vector_store
        self.query_normalizer = query_normalizer
        self.selector = selector
        self.candidate_k = candidate_k
        self.embed = lru_cache(maxsize=128)(
            lambda q: embedder.as_vector(embedder.embed(q))
        )
        self.rows = []
        self.lookup = {}
        for item in metadata_loader.load():
            n = TITLES.get(item["sequence"].strip(" :"))
            if not n or n in self.lookup:
                raise ValueError(
                    "Review src/article_numbers.json for " + item["sequence"]
                )
            self.lookup[n] = len(self.rows)
            self.rows.append(
                dict(
                    item,
                    article_number=n,
                    repealed="(ملغاه)" in clean(item["text"]).replace(" ", ""),
                )
            )
        self.bm = BM25Okapi([terms(x["text"]) for x in self.rows])
        self.max_distance = None
        self.rewrite = False
        self.reranker = None
        self.cross_encoder = None
        self.min_relevance = 0.005
        # The legal lexicon may contain evidence that a colloquial search misses.
        self.incident_ids = [
            i
            for i, row in enumerate(self.rows)
            if "اعتداء" in row["text"] and not row["repealed"]
        ]

    def lexical(self, q):
        scores = self.bm.get_scores(terms(q))
        return [
            int(i)
            for i in (-scores).argsort(kind="stable")
            if scores[i] > 0 and not self.rows[i]["repealed"]
        ][: self.candidate_k]

    def rerank_context(self, query, rows, m, *, subqueries=None):
        """Score the final shortlist, after any adaptive lexical supplement."""
        if not rows or self.cross_encoder is None or m["route"] == "number":
            return rows
        from .context import context_text

        with timed(m, "cross_encoder_ms"):
            prompts = subqueries if subqueries is not None else [query] * len(rows)
            scores = self.cross_encoder.predict(
                [(q, context_text(row)) for q, row in zip(prompts, rows, strict=True)]
            )
        if len(scores) != len(rows) or not all(0 <= v <= 1 for v in scores):
            raise ValueError("Invalid cross-encoder scores")
        ranked = sorted(zip(scores, rows), key=lambda pair: -pair[0])
        m["relevance_scores"] = {
            row["article_number"]: float(score) for score, row in ranked
        }
        if subqueries is not None:
            # Each score refers to a different question. Preserve the plan order.
            if min(scores) < self.min_relevance:
                m["low_confidence"] = "relevance"
                return []
            return rows
        if ranked[0][0] < self.min_relevance:
            m["low_confidence"] = "relevance"
            return []
        # Preserve secondary clauses for multipart questions.
        return [row for _, row in ranked]

    def _incident(self, info, refs, m, k):
        m.update(
            route="incident",
            incident_status=info.status,
            actor=info.actor,
            target=info.target,
        )
        if info.status != "resolved":
            return []
        if refs:
            if len(refs) != 1 or refs[0] not in self.lookup:
                m["incident_status"] = "conflict"
                return []
            ids = [self.lookup[refs[0]]]
        else:
            with timed(m, "bm25_ms"):
                ids = list(
                    dict.fromkeys(self.lexical(info.search)[:k] + self.incident_ids)
                )
        rows = [self.rows[i].copy() for i in ids]
        m["incident_candidates"] = [row["article_number"] for row in rows]
        rows = self.rerank_context(info.search, rows, m)
        matched = [row for row in rows if incident_evidence(row, info.actor)]
        if len(matched) != 1:
            if refs:
                m["incident_status"] = "conflict"
            m.setdefault("low_confidence", "missing_or_ambiguous_clause")
            return []
        score = m.get("relevance_scores", {}).get(matched[0]["article_number"])
        if score is not None and score < self.min_relevance:
            m["low_confidence"] = "relevance"
            return []
        return matched

    def _settlement(self, query, parts, m, k):
        """Search each facet independently so a single rare word cannot prune it."""
        m.update(route="settlement", intent="list" if len(parts) > 1 else "focused")
        if len(parts) > k:
            m["low_confidence"] = "incomplete_context"
            return []
        rows = []
        with timed(m, "bm25_ms"):
            for part in parts:
                matches = [
                    self.rows[i]
                    for i in self.lexical(part.search)
                    if part.matches(self.rows[i])
                ]
                if len(matches) != 1:
                    m["low_confidence"] = "missing_or_ambiguous_provision"
                    return []
                rows.append(matches[0].copy())
        return self.rerank_context(query, rows, m, subqueries=[p.search for p in parts])

    def retrieve(self, query, k, progress_callback=None, metrics=None, mode="adaptive"):
        m = {} if metrics is None else metrics
        refs = references(query)
        info = analyze(query)
        m["legal_intent"] = info.intent
        m["query_rewritten"] = info.search != query and mode in ("adaptive", "hybrid")
        if info.incident and mode in ("adaptive", "hybrid"):
            return self._incident(info, refs, m, k)
        if refs and mode != "dense":
            m["route"] = "number"
            if len(refs) > k or any(n not in self.lookup for n in refs):
                return []
            return [self.rows[self.lookup[n]].copy() for n in refs]
        if mode in ("adaptive", "hybrid") and self.max_distance is None:
            parts = settlement.plan(query)
            if parts:
                return self._settlement(query, parts, m, k)
        m["route"] = mode
        q = info.search if m["query_rewritten"] else query
        with timed(m, "bm25_ms"):
            sparse = (
                self.lexical(q)
                if mode in ("hybrid", "bm25") or (self.rewrite and mode == "adaptive")
                else []
            )
        if mode == "bm25":
            return [self.rows[i].copy() for i in sparse[:k]]
        if (
            self.rewrite
            and not sparse
            and mode != "dense"
            and info.intent == "general"
            and q == query
        ):
            with timed(m, "rewrite_ms"):
                q = self.query_normalizer.normalize(query) or query
        with timed(m, "embedding_ms"), profile_embedding(m):
            v = self.embed(q)
        if progress_callback:
            progress_callback(35)
        with timed(m, "faiss_ms"):
            distances, indices = self.vector_store.search(
                v, max(k, self.candidate_k), len(self.rows)
            )
            dense = [
                int(i)
                for d, i in zip(distances[0], indices[0])
                if i >= 0
                and not self.rows[i]["repealed"]
                and (self.max_distance is None or d <= self.max_distance)
            ]
        m["nearest_l2_squared"] = float(distances[0][0]) if indices[0][0] >= 0 else None
        if mode == "adaptive":
            sparse = []
            m["route"] = "dense"
            if not dense and self.max_distance is not None:
                m["route"] = "hybrid_fallback"
                with timed(m, "fallback_bm25_ms"):
                    sparse = self.lexical(query)
                dense = (
                    [
                        int(i)
                        for i in indices[0]
                        if i >= 0 and not self.rows[i]["repealed"]
                    ]
                    if sparse
                    else []
                )
        ids = fuse(dense, sparse)
        if self.reranker and ids:
            with timed(m, "rerank_ms"):
                scores = self.reranker.predict([(q, self.rows[i]["text"]) for i in ids])
                ids = [i for _, i in sorted(zip(scores, ids), reverse=True)]
        if progress_callback:
            progress_callback(60)
        return [self.rows[i].copy() for i in ids[:k]]
