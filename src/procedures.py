"""A separate local index of reviewed ministry service summaries."""

import json
from hashlib import sha256
from pathlib import Path

from rank_bm25 import BM25Plus

from .retriever import terms

FILE = Path(__file__).with_suffix(".json")
# Review the official pages again before accepting a change to text or links.
REVISIONS = {
    "hrsd-settlement": "8c8b5f1b7fdecc15736585b78e1bc5fee5b1290b73f575745b61368b67f85b67",
    "moj-filing": "646df40bf6cb0cea9485e84211132fc4e75b9ba7cdafc0c09f77916b730f5754",
}
STEPS = (
    (
        "hrsd-settlement",
        "إجراءات رفع دعوى التسوية الودية للخلافات العمالية والمستندات المطلوبة",
    ),
    ("moj-filing", "تقديم صحيفة الدعوى للمحكمة عبر ناجز بعد تعذر الصلح"),
)


def load_guides():
    """Missing, duplicated or unreviewed records cannot authorize a procedure."""
    try:
        docs = json.loads(FILE.read_text(encoding="utf8"))
    except (ValueError, OSError):
        return {}
    if not isinstance(docs, list):
        return {}
    guides = {}
    for doc in docs:
        if not isinstance(doc, dict) or not isinstance(doc.get("id"), str):
            return {}
        key = doc["id"]
        digest = sha256(
            json.dumps(doc, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        if key in guides or REVISIONS.get(key) != digest:
            return {}
        guides[key] = dict(
            id=key,
            source_type="procedure",
            source=doc["source"],
            source_url=doc["source_url"],
            reviewed=doc["reviewed"],
            sequence=doc["title"],
            article_number=None,
            text="\n".join([doc["title"], *doc["paragraphs"]]),
        )
    return guides


def search_guides(searches, retriever, metrics):
    """Search by stage, not by an article number or an LLM-supplied link."""
    docs = list(load_guides().values())
    if not docs:
        return []
    index = BM25Plus([terms(d["text"]) for d in docs], delta=0)
    expansion = {t for phrase in searches for t in terms(phrase)}
    selected, pairs = [], []
    for key, focus in STEPS:
        tokens = terms(focus)
        # A rewrite about conciliation must not outvote the court-filing
        # stage, even when the planner repeats it in several subquestions.
        scores = index.get_scores(tokens + sorted(expansion.intersection(tokens)))
        rank = int(scores.argmax())
        if scores[rank] <= 0 or docs[rank]["id"] != key:
            metrics["missing_stage"] = key
            return []
        selected.append(docs[rank])
        pairs.append((focus, docs[rank]["text"]))
    if retriever.cross_encoder is not None:
        scores = retriever.cross_encoder.predict(pairs)
        if len(scores) != len(pairs) or not all(
            retriever.min_relevance <= value <= 1 for value in scores
        ):
            return []
        metrics["procedure_relevance"] = {
            doc["id"]: float(score) for doc, score in zip(selected, scores)
        }
    return selected
