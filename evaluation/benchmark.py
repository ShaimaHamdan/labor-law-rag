"""Run from repository root with python -m evaluation.benchmark."""

import argparse, json, math, re
from collections import Counter
from dataclasses import replace
from src.config import Settings
from pathlib import Path
from time import perf_counter
import numpy as np
from src.rag import RAG
from src.retriever import TITLES
from src.planned_retrieval import source_id
from src.ollama_client import pooled_client
from src.data_loader import JsonlDataLoader
from .baseline import Retriever as Original
from .independent import audit_citations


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
        "hit@1": int(1 in hits),
        "precision@1": int(1 in hits),
        "recall@5": len(hits) / len(gold),
        "precision@5": len(hits) / 5,
        "mrr@5": 1 / hits[0] if hits else 0,
        "ndcg@5": dcg / ideal,
    }


def run_case(engine, mode, case, original=None, save_raw=False):
    group, q, gold = case
    metrics = {}
    raw = [] if save_raw else None
    start = perf_counter()
    if mode == "answers":
        answer, rows = engine.query(q, metrics=metrics, use_cache=False, raw_trace=raw)
    elif mode == "baseline":
        rows = original.retrieve(q, 5)
    else:
        rows = engine.retriever.retrieve(
            q, 5, metrics=metrics, mode="bm25" if mode == "offline" else mode
        )
        if mode == "adaptive":
            rows = engine.prepare_context(q, rows, metrics)
    ms = (perf_counter() - start) * 1000
    ids = [
        (
            source_id(x)
            if x.get("source_type") == "procedure"
            else TITLES[x["sequence"].strip(" :")]
        )
        for x in rows
    ]
    row = dict(
        group=group, question=q, gold=gold, found=ids, ms=round(ms, 5), stages=metrics
    )
    if gold:
        row.update(score(gold, ids))
    if mode == "answers":
        row.update(
            answer=answer,
            correct_abstention=bool(ids) == bool(gold),
        )
        if gold:
            row["retrieval"] = score(gold, metrics["retrieved"])
        row["evidence"] = [
            {
                "article": source_id(x),
                "citation": x["citation"],
                "paragraphs": x.get("evidence", [x["text"]]),
            }
            for x in rows
        ]
        if save_raw:
            row["raw"] = raw
    return row


def summarize(results):
    summary = {}
    for group in sorted({x["group"] for x in results}):
        part = [x for x in results if x["group"] == group]
        times = [x["ms"] for x in part]
        stats = {
            "n": len(part),
            "sequential_qps": round(1000 / float(np.mean(times)), 2),
        }
        for p in (50, 95, 99):
            stats[f"p{p}_ms"] = round(float(np.percentile(times, p)), 5)
        for key in (*score(["1"], []), "correct_abstention"):
            if key in part[0]:
                stats[key] = round(float(np.mean([x[key] for x in part])), 4)
        if "retrieval" in part[0]:
            stats["retrieval"] = {
                key: round(float(np.mean([x["retrieval"][key] for x in part])), 4)
                for key in part[0]["retrieval"]
            }
        profile = [
            x["stages"]["embedding_profile"]
            for x in part
            if "embedding_profile" in x["stages"]
        ]
        if profile:
            stats["embedding_cache_hits"] = sum(p["cache_hit"] for p in profile)
            cold = [p for p in profile if not p["cache_hit"]]
            stats["embedding_calls"] = len(cold)
            for unit in (
                "client_ms",
                "load_ms",
                "total_ms",
                "prompt_eval_ms",
                "outside_server_ms",
            ):
                values = [p[unit] for p in cold if unit in p]
                if values:
                    stats["embedding_" + unit + "_p95"] = round(
                        float(np.percentile(values, 95)), 3
                    )
        contexts = [x["stages"] for x in part if "context_articles" in x["stages"]]
        if contexts:
            stats["mean_context_k"] = round(
                float(np.mean([len(t["context_articles"]) for t in contexts])), 2
            )
            stats["filtered_articles"] = sum(
                len(t.get("planned_articles", t["context_articles"]))
                - len(t["context_articles"])
                for t in contexts
            )
            original = sum(t["candidate_chars"] for t in contexts)
            stats["context_char_reduction"] = (
                round(1 - sum(t["context_chars"] for t in contexts) / original, 4)
                if original
                else None
            )
        if "answer" in part[0]:
            stats["outcomes"] = dict(Counter(x["stages"]["outcome"] for x in part))
            attempts = [t for x in part for t in x["stages"].get("attempts", [])]
            stats["rejections"] = dict(
                Counter(t["outcome"] for t in attempts if t["outcome"] != "accepted")
            )
            stats["retries"] = sum(
                len(x["stages"].get("attempts", [])) > 1 for x in part
            )
            judged = [t for t in attempts if "faithfulness" in t]
            stats["judged_drafts"] = len(judged)
            stats["verification_only_retries"] = sum(
                "verification_retry" in t for t in attempts
            )
            calls = [call for t in attempts for call in t.get("calls", [])]
            for schema in ("Draft", "Verdict"):
                samples = [c for c in calls if c["schema"] == schema]
                if samples:
                    rates = [
                        c["tokens_per_second"]
                        for c in samples
                        if "tokens_per_second" in c
                    ]
                    counts = [c["eval_count"] for c in samples if "eval_count" in c]
                    stats[schema.lower() + "_calls"] = dict(
                        n=len(samples),
                        output_tokens=sum(counts) if counts else None,
                        median_tokens_per_second=(
                            round(float(np.median(rates)), 2) if rates else None
                        ),
                        length_stops=sum(
                            c.get("done_reason") == "length" for c in samples
                        ),
                    )

            stats["duplicate_retries_blocked"] = stats["rejections"].get(
                "duplicate_retry", 0
            )
            stats["filtered_claims"] = sum(
                len(t.get("dropped", []))
                for t in attempts
                if t["outcome"] == "accepted"
            )
            citations = sum(len(set(x["found"])) for x in part)
            stats["reference_citation_precision"] = (
                round(
                    sum(len(set(x["found"]) & set(x["gold"])) for x in part)
                    / citations,
                    4,
                )
                if citations
                else None
            )
            stats["response_coverage"] = round(
                sum(bool(x["found"]) for x in part) / len(part), 4
            )
            stats["deduplicated_claims"] = sum(
                t.get("deduplicated", 0) for t in attempts
            )
            stats["recovered_claims"] = sum(t.get("recovered", 0) for t in attempts)
            stats["entailment_rejections"] = stats["rejections"].get("not_entailed", 0)
            stats["low_confidence"] = sum("low_confidence" in x["stages"] for x in part)
            stats["evaluation_source"] = (
                "independent_model"
                if any(x["stages"].get("independent_review") for x in part)
                else "generator_self_review" if attempts else "no_model_review"
            )
            for key in ("faithfulness", "answer_relevancy"):
                stats[key] = (
                    round(float(np.mean([t[key] for t in judged])), 4)
                    if judged
                    else None
                )
        summary[group] = stats
    return summary


def quick_cases():
    # Prior topic regressions, one ordinary lookup, one repealed entry and negatives.
    topics = {"62", "69", "74", "76", "83", "95", "111", "113", "154", "84,85"}
    for group, q, gold in cases():
        if (
            (group == "topic" and ",".join(gold) in topics)
            or (group == "number" and gold[0] in ("80", "14"))
            or (group == "negative" and q in ("ما هي عاصمة اليابان؟", "نص المادة ٩٩٩"))
        ):
            yield group, q, gold


def benchmark(mode, engine, save_raw=False, quick=False):
    r = engine.retriever
    s = engine.settings
    original = None
    if mode == "baseline":
        original = Original(
            r.vector_store,
            JsonlDataLoader(s.metadata_file),
            engine.embedder,
            engine.llm,
            engine.llm,
            s.candidate_k,
        )
    startup = {}
    if mode != "offline":
        needed = {s.embedding_model}
        if mode in ("baseline", "answers"):
            needed.add(s.llm_model)
        if mode == "answers" and s.review_model:
            needed.add(s.review_model)
        try:
            loaded = {m.model for m in engine.llm.client.ps().models}
            startup["initial_state"] = (
                "cold"
                if not needed & loaded
                else ("resident" if needed <= loaded else "partial")
            )
        except Exception:
            startup["initial_state"] = "unknown"
    probe = ("warmup", "ما مدة إجازة العامل السنوية وفق النظام؟", [])
    for label in ("first_call_ms", "warm_call_ms"):
        r.embed.cache_clear()
        startup[label] = run_case(engine, mode, probe, original)["ms"]
    r.embed.cache_clear()
    results = [
        run_case(engine, mode, case, original, save_raw)
        for case in (quick_cases() if quick else cases())
        if mode == "answers" or case[0] != "negative"
    ]
    summary = summarize(results)
    if mode == "answers" and "topic" in summary:
        corpus = {row["article_number"]: row["text"] for row in r.rows}
        summary["topic"]["citation_audit"] = audit_citations(results, corpus)["summary"]
    return dict(
        version=7,
        local_pair_models=s.models_dir is not None,
        min_relevance=s.min_relevance,
        min_entailment=s.min_entailment,
        reviewer=engine.reviewer.model if mode == "answers" else None,
        reviewer_digest=engine.review_digest if mode == "answers" else None,
        ollama_host=s.ollama_host,
        generator=s.llm_model,
        quick=quick,
        mode=mode,
        answer_route=s.retrieval_mode,
        startup=startup,
        summary=summary,
        results=results,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["offline", "baseline", "dense", "hybrid", "adaptive", "answers"],
        default="offline",
    )
    parser.add_argument(
        "--save-raw",
        action="store_true",
        help="Keep model drafts locally for diagnosis",
    )
    parser.add_argument(
        "--answer-route", choices=["adaptive", "hybrid"], default="adaptive"
    )
    parser.add_argument(
        "--quick", action="store_true", help="Prior regressions and control cases"
    )
    host = parser.add_mutually_exclusive_group()
    host.add_argument(
        "--ipv4", action="store_true", help="Explicit IPv4 loopback (default)"
    )
    host.add_argument(
        "--localhost", action="store_true", help="Compare the legacy host"
    )
    parser.add_argument(
        "--reviewer", help="Different installed local model for online verification"
    )
    parser.add_argument("--model", help="Exact name of an installed local chat model")
    args = parser.parse_args()
    settings = Settings.from_root() if args.mode == "offline" else Settings.for_app()
    if args.ipv4:
        settings = replace(settings, ollama_host="http://127.0.0.1:11434")
    if args.localhost:
        settings = replace(settings, ollama_host="http://localhost:11434")
    if args.reviewer:
        if args.mode != "answers":
            parser.error("--reviewer requires answers")
        settings = replace(settings, review_model=args.reviewer)
    if args.model:
        if args.mode not in ("answers", "baseline"):
            parser.error("--model requires answers or baseline")
        models = pooled_client(settings.ollama_host).list().models
        if "cloud" in args.model.lower() or args.model not in {x.model for x in models}:
            parser.error("Choose a local model tag from ollama list")
        settings = replace(settings, llm_model=args.model)
    try:
        engine = RAG(replace(settings, retrieval_mode=args.answer_route))
    except ValueError as exc:
        parser.error(str(exc))
    report = benchmark(args.mode, engine, args.save_raw, args.quick)
    suffix = (
        "_hybrid" if args.mode == "answers" and args.answer_route == "hybrid" else ""
    )
    if args.quick:
        suffix += "_quick"
    if args.model:
        suffix += "_" + re.sub(r"[^a-zA-Z0-9_-]", "_", args.model)
    if args.ipv4:
        suffix += "_ipv4"
    if args.localhost:
        suffix += "_localhost"
    if args.reviewer:
        suffix += "_reviewer_" + re.sub(r"[^a-zA-Z0-9_-]", "_", args.reviewer)
    path = Path(__file__).with_name(args.mode + suffix + "_v7.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(report["startup"])
    print(report["summary"])
    print(path)


if __name__ == "__main__":
    main()
