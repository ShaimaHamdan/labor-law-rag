"""Check the user's question with real planning, retrieval and web citations."""

import json
from unittest.mock import patch

from app.app import app
from rag_query import _rag
from src.planned_retrieval import source_id
from src.procedures import load_guides

ORIGINAL = "اذا فصلت تعسفي ايش الاجراء المناسب على المادة 77"
CASES = (
    (ORIGINAL, "number"),
    ("اذا فصلت تعسفي ايش الاجراء المناسب", "hybrid"),
    ("فصلوني تعسفي وش أسوي؟", "hybrid"),
    ("إذا فُصلت تعسفيًا، إيش الإجراء المناسب على المادة ٧٧؟", "number"),
)


def check(client, question, expected_route):
    timings = {}

    def measure(q, **kwargs):
        return _rag.query(q, metrics=timings, use_cache=False, **kwargs)

    # Observe the application call without replacing the model or retrieval.
    with patch("app.app.rag_query", measure):
        r = client.post("/ask", json={"question": question})
    result = json.loads(r.data.splitlines()[-1])
    sources = result.get("sources", [])
    answer = result.get("answer", "")
    ids = [source_id(s) for s in sources]
    corpus = {s["article_number"]: s for s in _rag.retriever.rows}
    corpus.update(load_guides())
    ok = (
        r.status_code == 200
        and result["type"] == "result"
        and timings.get("planner") == "llm"
        and expected_route in timings.get("search_routes", [])
        and timings.get("outcome") == "verified_dispute"
        and ids == ["77", "hrsd-settlement", "moj-filing"]
        and all(
            t in answer for t in ["غير مشروع", "التسوية الودية", "تعذّر الصلح", "ناجز"]
        )
    )
    for i, s in enumerate(sources, 1):
        original = corpus.get(source_id(s), {})
        ok = ok and (
            s["citation"] == i
            and f"[المصدر {i}]" in answer
            and s["source_url"] == original.get("source_url")
            and s.get("evidence")
            and all(p in original["text"].splitlines() for p in s["evidence"])
        )
    print(
        "PASS" if ok else "FAIL",
        question,
        timings.get("planner"),
        timings.get("search_routes"),
        ids,
    )
    return bool(ok)


if __name__ == "__main__":
    with app.test_client() as client:
        passed = sum(check(client, *case) for case in CASES)
    print(f"{passed}/{len(CASES)}")
    raise SystemExit(int(passed != len(CASES)))
