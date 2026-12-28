# Original retrieval and V2

[Project overview](../README.md) · [Aggregate results](benchmark.csv) · [Topic questions](../evaluation/questions.tsv) · [Comparison code](../evaluation/compare.py)

## What was compared

V2 is the public name for the system measured in this comparison. The benchmark CSV and report filenames retain the internal build identifier `v7` so the results can be traced to the tested code.

Both systems select articles for an Arabic question. Scoring stops when the selection is ready for the answer stage.

| System | How the articles were selected | Source of the measurements |
| --- | --- | --- |
| Original | Normalize the query with a chat model, retrieve 15 FAISS candidates, sort by lexical overlap and distance, then ask the model to select from five. | Archived Windows `baseline.json` from the first evaluation harness. The [baseline implementation](../evaluation/baseline.py) preserves the [original retrieval design](https://github.com/ShaimaHamdan/labor-law-rag/tree/2fe3a6c0ecfb3c411232a7c64f5b04c28527e0a0). |
| V2 | Resolve numbers directly. For topics, search with Qwen3 embeddings, select the context and rerank the shortlist with a multilingual cross-encoder. | Full Linux CPU run of `adaptive` with local pair models enabled, using the [V2 retrieval code](https://github.com/ShaimaHamdan/labor-law-rag/tree/e2313f10b0871bef1e8c2abffb4466f9b3628319/src). |

The bundled metadata and FAISS index match across the two revisions. The comparison pairs each question by group and exact text, verifies its reference IDs and recalculates all ranking metrics from the returned IDs. It rejects missing, duplicate or relabeled cases and partial reports. The CSV contains aggregate values only.

- **70 topic questions** have provisional labels. Sixty-four have one reference and six have two. These are development examples and other articles may also be relevant.
- **249 article lookups** use alternating digit styles, such as `80` and `٨٠`. Each prompt is generated from the same [title map](../src/article_numbers.json) used by the direct route. The set includes inactive entries and checks mapping consistency.
- **Six negative controls** belong to the separate answers benchmark. They have no reference article to retrieve.

## Ranking results

| Group | System | Hit@1 | All references at 5 | Recall@5 | Precision@5 | MRR@5 | nDCG@5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Topics | Original | 58/70 | 63/70 | 0.9071 | 0.1971 | 0.8690 | 0.8770 |
| Topics | V2 | 66/70 | 69/70 | 0.9857 | 0.2143 | 0.9643 | 0.9693 |
| Numbers | Original | 10/249 | 10/249 | 0.0402 | 0.0080 | 0.0402 | 0.0402 |
| Numbers | V2 | 249/249 | 249/249 | 1.0000 | 0.2000 | 1.0000 | 1.0000 |

**Hit@1** counts questions with a reference at rank one. **All references at 5** requires the full label set within five positions. **Recall@5** averages the fraction of references found per question, giving partial credit on multi-article prompts. **Precision@5** always divides by five, so a single correct lookup scores 0.2 even when the system returns only that record. Repeated IDs receive credit once. **MRR@5** rewards the first relevant result and **nDCG@5** rewards earlier positions for all labeled results.

### Where V2 lost a first-place hit

Ten topic questions gained a top-ranked reference, two lost it and 58 had the same hit status. For full reference coverage at five, seven gained coverage, one lost it and 62 were unchanged.

| Question | Original | V2 | What happened |
| --- | --- | --- | --- |
| كيف تحسب مكافأة نهاية الخدمة؟ | 84 first | 86, 84, 85 | The expected article 84 remained at rank two. |
| هل أقدر أشتغل عند جهة ثانية أثناء إجازتي؟ | 118 first | 157, 102 | Article 118 was fourth among the five candidates. Planning retained 102 and 157, so reranking could no longer recover 118. |

To trace a miss, compare `candidate_articles`, `planned_articles`, `pre_rank_articles` and `context_articles` in the adaptive report. A useful next experiment is to rerank all five candidates before trimming and measure the change on unseen questions.

## Observed retrieval latency

| Group | Original p50 | V2 p50 | Original p95 | V2 p95 |
| --- | ---: | ---: | ---: | ---: |
| Topics | 795.39 ms | 135.42 ms | 2,051.67 ms | 331.47 ms |
| Numbers | 538.19 ms | 0.0474 ms | 597.63 ms | 0.0734 ms |

These are sequential request timings from **different hosts and warm-up procedures**. The original Windows report includes a first topic request of 101.5 seconds. The Linux V2 run excluded two startup probes (1,238.42 ms cold and 152.22 ms warm), then made 70 topic embedding calls with zero cache hits. Article lookups use an in-memory map. The figures exclude web rendering and final answer generation. They cannot isolate a software speedup or predict concurrent throughput.

The V2 run used Python 3.12.16, Ollama 0.40.26, `qwen3-embedding:0.6b` (digest prefix `ac6da0dfba84`), FAISS CPU 1.16.1 and ONNX Runtime 1.32.0. The cross-encoder scored topic relevance. The entailment model is used during answer checks and did not score retrieval quality.

## Run the comparison locally

Complete the [full setup](../README.md#run-locally) first. With both Ollama models available, run from the repository root.

```cmd
python -m evaluation.compare --csv comparison.csv
```

This runs the preserved original retriever and the V2 adaptive route in sequence. The harness times two startup probes separately for each route and clears the embedding cache before the scored questions. The original route uses `qwen3:8b` for normalization and selection. Check for `V7 local pair models: True` to match the V2 setup. Keep the same model tags, CPU/GPU configuration and idle load across runs. Repeat and record model residency before making latency claims.

The command writes `evaluation/baseline_v7.json` and `evaluation/adaptive_v7.json`. The suffix identifies the harness version. Repeating a run replaces its output files. Copy them elsewhere before rerunning if you need to keep a history.

If you have an archived original report, run only the V2 side with

```cmd
python -m evaluation.compare --baseline evaluation/baseline.json --csv comparison.csv
```

To recompute aggregates from two saved reports without inference, run

```cmd
python -m evaluation.compare --baseline evaluation/baseline_v7.json --current evaluation/adaptive_v7.json --csv comparison.csv
```

## Further checks

| Command | Scope |
| --- | --- |
| `python -m unittest discover -s tests` | Regression suite including the web flow and article comparisons. The live model smoke test is skipped without the ONNX bundle. |
| `python -m evaluation.adversarial` | 24 role-sensitive excerpt cases, 20 clarification cases and four intent-only controls. The article 80 paraphrase score is diagnostic and can vary by runtime. |
| `python -m evaluation.benchmark --mode offline` | BM25 and direct lookups without Ollama. |
| `python -m evaluation.benchmark --mode dense` | Dense search in isolation. |
| `python -m evaluation.benchmark --mode hybrid` | Lexical and dense search with reciprocal rank fusion and explicit number routing. |
| `python -m evaluation.benchmark --mode answers --quick` | Ten topic regressions, two direct lookups and two negatives. |
| `python -m evaluation.benchmark --mode answers` | Full engine run with 325 cases, including negative controls. Add `--answer-route hybrid` for the alternative route. |
| `python -m evaluation.connection` | Paired embedding calls to localhost and IPv4 loopback. Compare client and server timings in `evaluation/connection_v7.json`. |

### Read the answer reports

Top-level ranking scores in answers mode use **final citations**. The nested `retrieval` scores use the context selected for that request. Review coverage, abstention, rejection reasons and citation consistency together. A rejected draft may still contribute to the model estimates of faithfulness and answer relevance. The generator reviews its own drafts by default. Neither the ranking benchmark nor the citation audit establishes legal correctness.

- Use `--model MODEL_TAG` or `--reviewer REVIEWER_TAG` with an installed local chat model. A separate reviewer must have a different digest. Its calls count toward latency. Use `--localhost` to compare against the default IPv4 address.
- Use `--save-raw` only when you need drafts and verdicts. Treat evaluation JSON files as sensitive. Git ignores them by default.
- For a citation audit, run `python -m evaluation.independent evaluation/answers_quick_v7.json`. Add `--judge MODEL_TAG` for a separate blind review using another installed chat model distinct from the generator and online reviewer.
- Replay existing candidates without Ollama with `python -m evaluation.replay --models evaluation/dense_v7.json evaluation/hybrid_v7.json`. This tests selection on saved candidates, so it cannot measure new inference times.

## Model and application notes

| Role | Pinned weights | License |
| --- | --- | --- |
| Relevance | [mMARCO multilingual MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825) | Apache-2.0 |
| Entailment | [Multilingual DeBERTa MNLI/XNLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/tree/8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c) | MIT |

[Settings](../src/config.py) defaults to adaptive retrieval, a relevance cutoff of 0.005 and an entailment cutoff of 0.50. Both scores are uncalibrated. Set `quotes_only` for verbatim evidence. Use `RAG(Settings.for_app())` to enable verified local models in a Python integration.

The Flask endpoint `POST /ask` streams NDJSON. Send a `question` and optionally the latest signed `context` for a follow-up. The token stores limited state without the transcript and expires after 15 minutes or a server restart. Query and embedding caches are separate and remain in process memory. The local server allows two concurrent requests.

For corpus changes, stop the server, back up the index and metadata together, and review article headings, the number map and any revision-checked summaries. Rebuild from prepared chunks with `python build_faiss.py`. The optional `--index hnsw` changes the index and requires a fresh benchmark. Restart the server to clear caches.
