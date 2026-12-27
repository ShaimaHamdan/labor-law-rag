"""Replay saved candidate IDs or compare drafts, optionally with local reranking."""

import argparse, json
from pathlib import Path
from src.rag import RAG
from src.config import Settings
from src.evidence import Draft, Reject, parse, signature
from .benchmark import score


def replay(engine, report):
    rows = engine.retriever.rows
    table = {r["article_number"]: r for r in rows}
    topics = [x for x in report["results"] if x["group"] == "topic"]
    if not topics:
        raise ValueError("No topic questions")
    if report["mode"] == "answers":
        pairs = [x["raw"] for x in topics if len(x.get("raw", [])) == 2]
        if not pairs:
            raise ValueError("No pairs of saved drafts")
        identical = invalid = 0
        for a, b in pairs:
            try:
                identical += signature(parse(Draft, a["draft"])) == signature(
                    parse(Draft, b["draft"])
                )
            except Reject:
                invalid += 1
        return {
            "retry_pairs": len(pairs),
            "identical_claims": identical,
            "invalid_pairs": invalid,
        }
    if report["mode"] not in ("dense", "hybrid"):
        raise ValueError("Provide a dense, hybrid or answers report")
    contexts = []
    for x in topics:
        m = {"route": report["mode"]}
        engine.prepare_context(x["question"], [table[n] for n in x["found"]], m)
        m["hit_before_rank"] = int(
            bool(m["pre_rank_articles"]) and m["pre_rank_articles"][0] in x["gold"]
        )
        m["hit_after_rank"] = int(
            bool(m["context_articles"]) and m["context_articles"][0] in x["gold"]
        )
        m["planned"] = score(x["gold"], m["planned_articles"])["recall@5"]
        m["before"] = score(x["gold"], x["found"])["recall@5"]
        m["after"] = score(x["gold"], m["context_articles"])["recall@5"]
        m["question"] = x["question"]
        contexts.append(m)
    return {
        "topics": len(contexts),
        "cross_encoder": engine.retriever.cross_encoder is not None,
        "first_hit_before_ranking": sum(m["hit_before_rank"] for m in contexts),
        "first_hit_after_ranking": sum(m["hit_after_rank"] for m in contexts),
        "all_references_before": sum(m["before"] == 1 for m in contexts),
        "all_references_planned": sum(m["planned"] == 1 for m in contexts),
        "all_references_after": sum(m["after"] == 1 for m in contexts),
        "chars_before": sum(m["candidate_chars"] for m in contexts),
        "chars_planned": sum(m["planned_chars"] for m in contexts),
        "filter_regressions": [
            m["question"] for m in contexts if m["after"] < m["planned"]
        ],
        "chars_after": sum(m["context_chars"] for m in contexts),
        "regressions": [m["question"] for m in contexts if m["after"] < m["before"]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument(
        "--models",
        action="store_true",
        help="Rerank saved candidates with installed V6 models",
    )
    args = parser.parse_args()
    engine = RAG(Settings.for_app() if args.models else Settings.from_root())
    if args.models and engine.retriever.cross_encoder is None:
        parser.error("First run python -m src.local_models")
    for path in args.reports:
        print(path.name, replay(engine, json.loads(path.read_text(encoding="utf8"))))
