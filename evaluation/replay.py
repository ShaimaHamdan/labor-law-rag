"""Replay saved dense IDs or V2 retry drafts locally. No inference."""

import argparse, json
from pathlib import Path
from src.rag import RAG
from src.evidence import Draft, parse, signature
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
        return {
            "retry_pairs": len(pairs),
            "identical_claims": sum(
                signature(parse(Draft, a["draft"]))
                == signature(parse(Draft, b["draft"]))
                for a, b in pairs
            ),
        }
    if report["mode"] != "dense":
        raise ValueError("Provide a dense or answers report")
    contexts = []
    for x in topics:
        m = {"route": "dense"}
        engine.planner.select(x["question"], [table[n] for n in x["found"]], m)
        m["before"] = score(x["gold"], x["found"])["recall@5"]
        m["after"] = score(x["gold"], m["context_articles"])["recall@5"]
        m["question"] = x["question"]
        contexts.append(m)
    return {
        "topics": len(contexts),
        "all_references_before": sum(m["before"] == 1 for m in contexts),
        "all_references_after": sum(m["after"] == 1 for m in contexts),
        "chars_before": sum(m["candidate_chars"] for m in contexts),
        "chars_after": sum(m["context_chars"] for m in contexts),
        "regressions": [m["question"] for m in contexts if m["after"] < m["before"]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    engine = RAG()
    for path in parser.parse_args().reports:
        print(path.name, replay(engine, json.loads(path.read_text(encoding="utf8"))))
