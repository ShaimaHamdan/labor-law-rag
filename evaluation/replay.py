"""Replay saved retrieval IDs or compare retry drafts locally. No inference."""

import argparse, json
from pathlib import Path
from src.rag import RAG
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
        engine.planner.prepare(
            x["question"],
            [table[n] for n in x["found"]],
            m,
            allow_supplement=report["mode"] == "dense",
        )
        m["planned"] = score(x["gold"], m["planned_articles"])["recall@5"]
        m["before"] = score(x["gold"], x["found"])["recall@5"]
        m["after"] = score(x["gold"], m["context_articles"])["recall@5"]
        m["question"] = x["question"]
        contexts.append(m)
    return {
        "topics": len(contexts),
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
    engine = RAG()
    for path in parser.parse_args().reports:
        print(path.name, replay(engine, json.loads(path.read_text(encoding="utf8"))))
