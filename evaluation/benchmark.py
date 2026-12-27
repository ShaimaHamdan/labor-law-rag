"""Run from repository root with python -m evaluation.benchmark."""

import argparse, json, math
from pathlib import Path
from time import perf_counter
import numpy as np
from src.rag import RAG
from src.llm import INSUFFICIENT_ANSWER
from src.retriever import TITLES
from src.embedding import OllamaEmbedding
from src.data_loader import JsonlDataLoader
from .baseline import Retriever as Original


def cases():
    for line in (
        Path(__file__)
        .with_name("questions.tsv")
        .read_text(encoding="utf8")
        .splitlines()
    ):
        label, q = line.split("\t")
        yield "topic" if label != "-" else "negative", q, (
            [] if label == "-" else label.split(",")
        )
    for i, n in enumerate(TITLES.values()):
        if i % 2:
            n_display = n.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
        else:
            n_display = n
        yield "number", "نص المادة " + n_display, [n]


def score(gold, found):
    hits = [i + 1 for i, n in enumerate(found[:5]) if n in gold and n not in found[:i]]
    dcg = sum(1 / math.log2(i + 1) for i in hits)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 5)))
    return {
        "recall@5": len(hits) / len(gold),
        "precision@5": len(hits) / 5,
        "mrr@5": 1 / hits[0] if hits else 0,
        "ndcg@5": dcg / ideal,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["offline", "baseline", "dense", "hybrid", "answers"],
        default="offline",
    )
    mode = parser.parse_args().mode
    engine = RAG()
    r = engine.retriever
    s = engine.settings
    if mode == "baseline":
        original = Original(
            r.vector_store,
            JsonlDataLoader(s.metadata_file),
            OllamaEmbedding(s.embedding_model, s.ollama_host),
            engine.llm,
            engine.llm,
            s.candidate_k,
        )
    results = []
    for group, q, gold in cases():
        if group == "negative" and mode != "answers":
            continue
        metrics = {}
        start = perf_counter()
        if mode == "answers":
            answer, rows = engine.query(q, metrics=metrics)
        elif mode == "baseline":
            rows = original.retrieve(q, 5)
        else:
            rows = r.retrieve(
                q, 5, metrics=metrics, mode="bm25" if mode == "offline" else mode
            )
        ms = (perf_counter() - start) * 1000
        ids = [TITLES[x["sequence"].strip(" :")] for x in rows]
        row = dict(
            group=group,
            question=q,
            gold=gold,
            found=ids,
            ms=round(ms, 4),
            stages=metrics,
        )
        if gold:
            row.update(score(gold, ids))
        if mode == "answers":
            row.update(
                answer=answer,
                correct_abstention=(answer == INSUFFICIENT_ANSWER) == (not gold),
            )
        results.append(row)
    summary = {}
    for group in sorted({x["group"] for x in results}):
        part = [x for x in results if x["group"] == group]
        times = [x["ms"] for x in part]
        stats = {"n": len(part), "sequential_qps": round(1000 / np.mean(times), 2)}
        for p in (50, 95, 99):
            stats[f"p{p}_ms"] = round(float(np.percentile(times, p)), 4)
        for key in ("recall@5", "precision@5", "mrr@5", "ndcg@5", "correct_abstention"):
            if key in part[0]:
                stats[key] = round(float(np.mean([x[key] for x in part])), 4)
        summary[group] = stats
    report = dict(mode=mode, summary=summary, results=results)
    Path(__file__).with_name(mode + ".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(summary)


if __name__ == "__main__":
    main()
