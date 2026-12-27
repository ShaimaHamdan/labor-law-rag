"""Compare original retrieval with the final V7 context, before answer generation."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path

from src.config import Settings
from src.rag import RAG
from .benchmark import benchmark, cases, score, summarize


def paired_rows(report, mode, expected):
    """Require identical test IDs and labels. Recompute scores from ordered IDs."""
    if report.get("mode") != mode or report.get("quick"):
        raise ValueError(f"Expected a full {mode} retrieval report")
    if mode == "adaptive" and report.get("version") != 7:
        raise ValueError("Use an adaptive report produced by V7")
    rows = {}
    for item in report["results"]:
        key = (item["group"], item["question"])
        if key in rows or key not in expected or item["gold"] != expected[key]:
            raise ValueError(f"Duplicate, unexpected or relabeled case in {mode}")
        ids = item["found"]
        if not isinstance(ids, list) or not all(isinstance(n, str) for n in ids):
            raise ValueError("Expected an ordered list of article IDs")
        ms = item["ms"]
        if not isfinite(ms) or ms < 0:
            raise ValueError("Invalid elapsed time")
        rows[key] = dict(group=key[0], ms=ms, stages={}, **score(expected[key], ids))
    if rows.keys() != expected.keys():
        raise ValueError(f"Missing evaluation cases in {mode}")
    return rows


def compare(original, current):
    expected = {(g, q): ids for g, q, ids in cases() if g != "negative"}
    before = paired_rows(original, "baseline", expected)
    after = paired_rows(current, "adaptive", expected)
    results = []
    for group in ("topic", "number"):
        keys = [k for k in expected if k[0] == group]
        for label, data in (("original", before), ("v7", after)):
            rows = [data[k] for k in keys]
            if not any(row["ms"] > 0 for row in rows):
                raise ValueError("No positive timings for " + group)
            metrics = summarize(rows)[group]
            results.append(
                dict(
                    group=group,
                    system=label,
                    n=len(rows),
                    top1_hits=sum(r["hit@1"] for r in rows),
                    all_at_5=sum(r["recall@5"] == 1 for r in rows),
                    **{
                        name: metrics[name]
                        for name in (
                            "hit@1",
                            "recall@5",
                            "precision@5",
                            "mrr@5",
                            "ndcg@5",
                            "p50_ms",
                            "p95_ms",
                        )
                    },
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", type=Path, help="Reuse a full original retrieval JSON"
    )
    parser.add_argument(
        "--current", type=Path, help="Reuse a full V7 adaptive retrieval JSON"
    )
    parser.add_argument("--csv", type=Path, help="Export aggregate metrics only")
    args = parser.parse_args()
    if args.csv and args.csv.suffix.lower() != ".csv":
        parser.error("Choose a .csv output path")
    engine = None
    if not (args.baseline and args.current):
        engine = RAG(Settings.for_app())

    def get_report(path, mode):
        if path:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        report = benchmark(mode, engine)
        dest = Path(__file__).with_name(f"{mode}_v7.json")
        dest.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )
        return report

    try:
        baseline = get_report(args.baseline, "baseline")
        current = get_report(args.current, "adaptive")
        rows = compare(baseline, current)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))
    print("V7 local pair models:", current.get("local_pair_models"))
    if args.baseline or args.current:
        print("Saved reports in use. Compare latency only under matched conditions.")
    for row in rows:
        print(row)
    if args.csv:
        with args.csv.open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
