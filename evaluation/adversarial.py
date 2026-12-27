"""Exercise real application routing on role swaps, negation and ambiguous Arabic."""

import json
from pathlib import Path

from src.arabic import analyze
from src.config import Settings
from src.rag import RAG
from .independent import audit_citations
from .benchmark import run_case


def article_80_probe(engine, corpus):
    """Report a runtime-sensitive paraphrase separately from the excerpt cases."""
    if engine.nli is None:
        return None
    premise = corpus["80"].splitlines()[2]
    statement = "من حالات الاعتداء أن يعتدي العامل على مديره أثناء العمل أو بسببه."
    score = engine.nli.entailment(premise, statement)
    threshold = engine.settings.min_entailment
    return dict(
        article="80",
        statement=statement,
        score=score,
        threshold=threshold,
        meets_threshold=score > 0 and score >= threshold,
    )


def evaluate(engine):
    cases = Path(__file__).with_suffix(".tsv").read_text(encoding="utf8").splitlines()
    corpus = {x["article_number"]: x["text"] for x in engine.retriever.rows}
    results = []
    for line in cases:
        expected, article, q = line.split("\t")
        info = analyze(q)
        gold = [] if article == "-" else [article]
        row = dict(question=q, expected=expected, article=article)
        if expected == "ordinary":
            # These are classifier controls, not questions that should abstain.
            row.update(outcome=info.status, passed=not info.incident)
        elif not info.incident:
            row.update(outcome="missed_incident", passed=False)
        else:
            response = run_case(engine, "answers", ("topic", q, gold))
            m = response["stages"]
            if gold:
                ok = (
                    m["outcome"] == "verified_excerpt"
                    and m.get("actor") == expected
                    and response["found"] == gold
                    and audit_citations([response], corpus)["summary"]["consistent"]
                    == 1
                    and len(response["evidence"][0]["paragraphs"]) == 2
                )
            else:
                ok = (
                    m.get("incident_status") == expected
                    and m["outcome"] == "clarification"
                    and not response["found"]
                )
            row.update(
                outcome=m["outcome"],
                found=response["found"],
                passed=ok,
                ms=response["ms"],
                scores=m.get("relevance_scores"),
            )
        results.append(row)
    return dict(
        version=7,
        local_pair_models=engine.nli is not None,
        nli_probe=article_80_probe(engine, corpus),
        passed=sum(x["passed"] for x in results),
        total=len(results),
        results=results,
    )


if __name__ == "__main__":
    result = evaluate(RAG(Settings.for_app()))
    path = Path(__file__).with_name("adversarial_v7.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(result["passed"], "/", result["total"], path)
    if probe := result["nli_probe"]:
        print(
            f"Article 80 paraphrase (diagnostic only) score={probe['score']:.6f} "
            f"threshold={probe['threshold']} meets_threshold={probe['meets_threshold']}"
        )
    if result["passed"] != result["total"]:
        raise SystemExit(1)
