# Saudi Labor Law – Arabic RAG Application

An Arabic AI-powered application that uses **Retrieval-Augmented Generation (RAG)** to retrieve, analyze, and answer questions about the Saudi Labor Law using relevant legal provisions as supporting evidence.

The project combines semantic search, vector-based retrieval, and locally hosted Large Language Models (LLMs) to provide context-grounded answers based on retrieved legal documents.

## Overview

Understanding legal regulations often requires searching through lengthy documents and identifying the specific articles relevant to a particular question.

This project addresses that challenge by building a Retrieval-Augmented Generation system that enables users to ask questions in Arabic and retrieve relevant provisions from the Saudi Labor Law.

Instead of relying solely on the language model's internal knowledge, the application retrieves relevant legal content and uses it as context for generating answers.

## Key Features

- **Arabic Question Answering:** Ask questions about Saudi Labor Law using natural Arabic language.
- **Retrieval-Augmented Generation (RAG):** Combines document retrieval with LLM-based answer generation.
- **Semantic Search:** Retrieves relevant legal content based on the meaning and context of user queries.
- **Vector Search:** Uses FAISS for efficient similarity-based document retrieval.
- **Arabic Text Processing:** Processes and organizes Arabic legal documents into searchable chunks.
- **Source-Grounded Responses:** Generates answers using retrieved legal provisions to support response accuracy and traceability.
- **Local LLM Integration:** Uses Ollama to run language models locally without relying on external LLM APIs.

## V7 web answers and follow-ups

Try `ضربت المدير العام ايش اعمل؟` in the search box. Choose `خارج الدوام`, then `نعم، بسبب العمل` or `لا، لسبب شخصي`. You can also correct the roles with `المدير هو اللي ضربني`. The top form always starts a separate search. The follow-up field accepts a limited set of clarifications, including requests like `اعرض نص المادة` or `اشرحها` after a single-source answer. A new substantive question runs its own retrieval.

- The web app summarizes the two supported incident directions using conditional Arabic wording. The source must pass the existing role and relevance checks. The web layer additionally verifies the cited introduction, the condition, its position, and a fingerprint of their text before using a summary. The current matches are article 80 item 1 and article 81 item 4. Changes require review of the source and wording in `src/conversation.py`. Otherwise the original engine result remains in place.
- Only recognized requests for next steps receive a separate general guidance section. Users can expand the cited excerpt or full provision and open the official ministry page. No additional model call is needed for these summaries. Setting `quotes_only` keeps the original quotation path.
- The local Flask API still streams NDJSON from `POST /ask`. Clients may echo the latest result's `context` with their next `question`. Optional fields include `guidance`, `prompt`, `options` and `sources[].clause_number`. Never append general guidance to the cited statutory text.
- The signed context carries a stage and, where relevant, an actor, intent flag and article number. It contains no transcript. It expires after 15 minutes and becomes invalid on server restart. The interface keeps the token in page memory and clears it on reset or reload. This design targets the included single-process local server. The existing in-memory query and embedding caches are separate.
- The command line and the V6 benchmarks continue to exercise the underlying engine. Run `python -m unittest discover -s tests -p test_v7.py` for the additional web and multi-turn checks. The two optional models, their directory and the installation commands are unchanged.

### Numbered article comparisons

Try `ايش هي مبررات مادة 80 و ايش الفرق عن المادة 77`. A question that asks for a list and a comparison gets the larger `multi_list` budget. Comparisons with multiple explicit article numbers must retain citations for all requested articles after review. Article labels are checked against the cited records separately from quantities such as days and payment amounts.

For general comparisons of articles 77 and 80 and requests to list the grounds in article 80, the engine can assemble reviewed Arabic summaries locally. It uses the retrieved records in the requested order and checks each complete article against the revision in `src/article_briefs.py`. The fingerprints cover the title and all provisions, with line endings and outer line whitespace normalized. Changes to the source require checking the wording before updating its fingerprint. Personal scenarios, additional facts, other article pairs and changed revisions use the normal pipeline. This feature does not require an extra model download. Run `python -m unittest discover -s tests -p test_comparison.py` for these regressions.

## V6 changes

- Analyze the original Arabic question for intent, speaker, actor, target and uncertainty. Rewrite common dialect expressions for retrieval only. Generation still sees the original question.
- Handle recognized workplace assaults with a separate evidence path. Search the local corpus for candidate clauses and check the direction of the act. Return the complete governing introduction and matching condition from the same article. No model generates a new legal condition. The router reads the text and does not select an article by its number.
- For example, `ضربت المدير العام ايش اعمل؟` asks about a worker acting against a manager. `المدير العام ضربني` reverses the roles. A denial, conflicting reference, missing role, mutual incident or unclear connection to work can lead to a clarification with no citation. Explicit text requests such as `نص المادة 16` still return the original record.
- With the V6 weights installed, rerank the shortlist with a multilingual cross-encoder, then check generated statements against their own cited paragraphs with a separate natural language inference (NLI) model. Include a list's introductory paragraph in the evidence. Exact full quotations need no NLI prediction.
- Use `Settings.min_relevance` (0.005 on the reranker's sigmoid scale) and `Settings.min_entailment` (0.50 on the NLI softmax scale) as initial cutoffs. These scores are uncalibrated. Below the relevance cutoff the engine withholds the answer. A weak or overlong premise and hypothesis can trigger the existing correction attempt. If support is still missing, the engine abstains.

The Arabic rules cover a limited set of expressions and roles. Some statements may be valid despite low NLI scores. The two models can add CPU latency and memory usage. Validate with unseen questions and human review before changing thresholds or drawing conclusions about legal accuracy.

## V6 retrieval and answers

1. Look up explicit article numbers from the title map. Requests for the article text bypass inference. Numbered records stay intact.
2. Use exact FAISS search on the adaptive route. Initially keep two articles for focused questions or definitions, three for explanations, alternatives or lists, and four for multi-part questions. A distinctive term may add a unique article. Hybrid fusion considers at least three candidates when available.
3. Trim weak secondary articles using corpus frequency and Arabic word overlap. Skip this step for explicit references, definitions and multi-part questions. A glossary lookup can still keep the introduction and a matching entry. This heuristic may miss paraphrases. Compare `candidate_articles`, `planned_articles` and `context_articles`.
4. Generate JSON claims bound to paragraph IDs. Remove repeated statements after normalizing spelling and punctuation. Keep the first citation binding. Python checks references and compares digits, common Arabic counts up to 99 with units, and some explicit minimum and maximum expressions. Original quotations are unchanged. The rules do not cover every grammatical form or prove semantic equivalence.
5. Review each claim for support and relevance. Rebuild citations from retained claims. A reviewer must also mark the resulting answer complete. The default uses the generator for review. A different installed chat model can verify claims with `--reviewer` or `Settings.review_model`.
6. Allow one correction. A truncated draft gets a larger output budget up to the configured cap. An invalid verdict retries verification alone. For incomplete drafts with discarded claims, keep supported statements, merge the correction, remove overlaps and review the combined answer again. A cleaned subset may pass only after a fresh completeness check. Unchanged rejected drafts, explicit abstentions and unresolved failures return the insufficient-evidence message.

Each engine shares a single Ollama client for embeddings, generation and verification. The default endpoint is `http://127.0.0.1:11434`. The HTTP pool holds up to four idle connections for 60 seconds, configurable with `pool_idle_seconds`. This is separate from Ollama model residency. Each process caches 128 embeddings and up to 32 successful answers. The web app serves two requests concurrently.

The default is `retrieval_mode="adaptive"`. Use `"hybrid"` for BM25 and reciprocal rank fusion. With a distance cutoff, adaptive retrieval skips the distinctive-term supplement and can fall back to hybrid search when all dense hits miss the cutoff and BM25 has hits.

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ShaimaHamdan/labor-law-rag.git
cd labor-law-rag
git switch rag-v7
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements-v6.txt
python -m src.local_models
```

The second command downloads about 490 MB once to `.models/v6/` and verifies the four files against pinned SHA-256 digests. The installer fetches only model assets. Restart the application after installation. The Flask app, CLI and answers benchmark use the verified files locally. For Python integrations use `RAG(Settings.for_app())`. The base `RAG()` constructor and the offline BM25 benchmark keep network-free defaults.

| Role | Pinned model | License |
| --- | --- | --- |
| Relevance | [mMARCO multilingual MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/tree/1427fd652930e4ba29e8149678df786c240d8825) | Apache-2.0 |
| Entailment | [Multilingual DeBERTa MNLI/XNLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/tree/8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c) | MIT |

For a lightweight installation use `python -m pip install -r requirements.txt` and skip model setup. The role and quotation rules remain active. Cross-encoder scoring and neural entailment checks require the extra dependencies and weights. No weights or local benchmark reports are committed.

### 4. Install and Configure Ollama

Download and install Ollama:

https://ollama.com/

Pull the required models:

```bash
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
```

Ensure Ollama is running before starting the application.

### 5. Run the Application

```bash
python app/app.py
```

Open [the local interface](http://127.0.0.1:5000). To test the supplied data without a model server, run `python rag_query.py "نص المادة ٨٠"`.

The general question-answering pipeline requires Ollama and the supplied corpus and index. The direct article and supported assault paths can run without Ollama. On Windows, stop an existing server with Ctrl+C before switching branches.

## Data Source

The project is based on the Saudi Labor Law published by the Saudi Ministry of Human Resources and Social Development (HRSD).

Official source:

https://www.hrsd.gov.sa/

The document collection contains structured legal articles and associated metadata used for retrieval and answer generation.

## Design Considerations

- **Grounded Generation:** Answers are generated using retrieved legal context rather than relying exclusively on model-generated knowledge.
- **Retrieval Relevance:** Semantic retrieval helps identify legal provisions related to the user's question.
- **Local Execution:** Local model inference supports data control and reduces dependence on external AI APIs.
- **Traceability:** Retrieved legal provisions provide supporting context for generated responses.

## Limitations

- The quality of generated answers depends on the relevance and completeness of retrieved legal documents.
- The application is an experimental AI-assisted legal information tool and does not replace professional legal advice.
- Generated responses should be verified against the official Saudi Labor Law and its latest amendments.
- Local execution requires sufficient computational resources for the selected language and embedding models.

## Evaluation

Run from the project root with Python 3.12 and the dependencies above.

```bash
python -m unittest discover -s tests
python -m evaluation.adversarial
python -m evaluation.benchmark --mode offline
```

The adversarial suite checks 48 development cases. It covers role reversals, Arabic dialect, denials, accusations, unrelated uses of the verb, missing context and conflicting instructions. It saves `evaluation/adversarial_v6.json` and exits with an error on any failure. Ordinary-language controls test intent classification only. A passing result does not establish accuracy on unseen questions.

The live smoke test verifies the returned article and quotation, checks a clear Arabic statement and its negation, and rejects the unrelated article 16 claim. The harder article 80 paraphrase must score above a denial, but its score can cross the 0.50 cutoff with different ONNX optimizations. The adversarial command prints this score separately and saves it in `nli_probe`. A value of `meets_threshold=false` means the NLI check would reject that paraphrase. The underlying engine quotes the source directly. The diagnostic is separate from the 48 cases.

The model smoke test is skipped on a lightweight installation. Check `local_pair_models` in a V6 report to confirm whether the local weights were active. Diagnostic fields include `legal_intent`, `actor`, `target`, `incident_status`, `relevance_scores`, `low_confidence` and per-attempt `entailment_scores`. A null entailment score denotes a full quotation. `verified_excerpt` indicates an extractive response and `clarification` indicates a request for more information.

The offline run on the supplied corpus produced the following results.

| Group | Cases | Recall@5 | MRR@5 | nDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| Arabic topic questions, BM25 only | 70 | 0.8357 | 0.6929 | 0.7246 |
| Number routing, map consistency | 249 | 1.0000 | 1.0000 | 1.0000 |

Topic labels in `evaluation/questions.tsv` are provisional and may omit relevant articles. Number cases come from the same title map used for lookup. They test routing consistency only. Neither group measures legal accuracy or end-to-end answer quality.

With Ollama running, compare the original retrieval pipeline, dense retrieval, hybrid retrieval and final citations in separate runs.

```bash
python -m evaluation.benchmark --mode baseline
python -m evaluation.benchmark --mode dense
python -m evaluation.benchmark --mode hybrid
python -m evaluation.benchmark --mode adaptive
python -m evaluation.benchmark --mode answers --quick --save-raw
python -m evaluation.benchmark --mode answers
python -m evaluation.benchmark --mode answers --answer-route hybrid
```

The short answers run covers ten topic regressions, two direct lookups and two negatives. It writes `evaluation/answers_quick_v6.json`. The full default run writes `evaluation/answers_v6.json` and preserves prior outputs. The hybrid comparison has its own filename. The optional `--save-raw` flag keeps drafts and verifier outputs in local evaluation files. Treat them as sensitive. They are ignored by Git and never included in the web response.

### V6 timing and model comparisons

The initial draft budget varies from 256 tokens for focused requests to 1,280 for lists. A `length` stop triggers a single retry with twice the initial budget, capped at `max_output_tokens`. A second truncated draft fails closed. Inspect `draft_calls`, `verdict_calls`, `verification_only_retries`, `deduplicated_claims`, `recovered_claims` and `filtered_articles`.

Use these optional commands to compare hosts and models.

```cmd
python -m evaluation.connection
python -m evaluation.benchmark --mode answers --quick --localhost
python -m evaluation.benchmark --mode answers --quick --model MODEL_TAG
python -m evaluation.benchmark --mode answers --quick --reviewer REVIEWER_TAG
```

The connection probe alternates host order for 70 matched pairs, checks vector consistency and writes `evaluation/connection_v6.json`. It measures embeddings in isolation. The answers benchmark uses IPv4 by default and still accepts `--ipv4`. The legacy host, explicit IPv4, alternate generator and alternate reviewer runs have distinct output names.

Replace tags with exact installed, local chat model names from `ollama list` that support structured output. An embedding model cannot review answers. The reviewer must have a different digest from the generator. Its inference time counts toward answer latency. No additional model is required for a default run. Compare `evaluation_source` and `reviewer` before interpreting scores.

### Reading the reports

- Startup probes are excluded from aggregate metrics. Check `initial_state` for model residency before interpreting the first call as cold. Rerun after a fresh Ollama start for a cold measurement. Timed cases bypass the answer cache. The embedding cache is cleared after warmup.
- For answers, `found` and top-level ranking metrics measure citations. The nested `retrieval` metrics use candidates from that same request. Hit@1 and Precision@1 coincide with one returned position. The six negative controls contribute to abstention metrics only.
- Each attempt records stage times and a reason, e.g. `model_abstention`, `invalid_draft`, `unknown_paragraph`, `unsupported_claim` or `incomplete`. Rejections count attempts. Outcomes count questions. Inspect both before attributing a failure to retrieval.
- Faithfulness averages the fraction of supported statements per judged draft. Answer relevancy averages the per-draft fraction of on-topic claims. These metrics include rejected drafts and retries. Both are null without valid verdicts. These are model estimates and require human review. Coverage, abstention and citation retrieval must be interpreted alongside them.

- `embedding_profile` separates cache hits from Ollama calls and records client time, model load time, total server time, prompt evaluation time and token count where available. Server timings can overlap. The client minus server difference includes serialization and scheduling. It does not isolate network delay.
- `context_char_reduction` counts source characters, excluding prompt wrappers. `reference_citation_precision` measures the share of cited article IDs in the provisional labels. Neither measures legal correctness.

### Local regression checks

If you have the earlier reports, replay candidate selection and compare retry signatures without calling Ollama.

```cmd
python -m evaluation.replay evaluation/dense.json evaluation/hybrid.json evaluation/answers_quick_ipv4_v4.json
python -m evaluation.replay --models evaluation/dense.json evaluation/hybrid.json
```

The replay uses saved candidate IDs and the current corpus. The optional `--models` flag also reranks the shortlisted articles and reports how often a reference ranked first before and after that step. Neither run re-embeds the queries. It compares all reference IDs and character counts before planning, after planning and after filtering. Retry comparisons report malformed pairs separately. It cannot measure new answer quality or inference latency. These are development cases. Validate on separate questions before making general performance claims.

### Independent checks

Each V6 answers benchmark runs a model-free citation audit after timing. This compares final topic citation markers, article IDs and quoted paragraphs with the local corpus. A consistent citation may still be irrelevant or support only part of an answer. To list inconsistent cases from a V3 through V6 report, run the following command.

```cmd
python -m evaluation.independent evaluation/answers_quick_v6.json
```

The result goes to a separate `_citations.json` file.

### Optional blind review

After timing, choose a locally installed Arabic-capable chat model distinct from both the generator and any online reviewer. Replace `MODEL_TAG` with its exact tag from `ollama list`. No model is downloaded by this command.

```cmd
python -m evaluation.independent evaluation/answers_quick_v6.json --judge MODEL_TAG
```

The command checks that the installed tags have different digests. It writes a separate `_review.json` beside the input. The reviewer sees the question, final answer, citations and reference texts without prior verdicts or drafts. It scores answered topics only and reports abstentions separately. A different digest does not guarantee independent errors. Have a qualified reviewer assess high-impact decisions.

## Settings and updates

In `src/config.py`, enable `quotes_only` for verbatim evidence or `rewrite` for question rewriting when BM25 has no matches. Set `max_distance` only after calibrating squared L2 distances on labeled queries. An additional custom reranker before context selection requires `pip install sentence-transformers` and a local multilingual cross-encoder directory in `reranker_path`.

The bundled index is exact Flat L2. Stop the app before changes. Back up metadata and index together, review updated headings and the article map, then run `python build_faiss.py` from prepared chunks. Use `python build_faiss.py --index hnsw` for an approximate index experiment. Restart after rebuilding to clear caches. If interrupted, restore both files together. The corpus uses one record per title. Dates and legal currency require independent verification.

## Author

**Shaima Alharbi**

Data Science | Artificial Intelligence | Generative AI | NLP

GitHub: [ShaimaHamdan](https://github.com/ShaimaHamdan)

---

*This project was developed as an applied exploration of Retrieval-Augmented Generation, Arabic NLP, vector search, and locally hosted Large Language Models.*
