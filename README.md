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

## V4 retrieval and answers

1. Look up explicit article numbers from the title map. Standalone text requests bypass inference. Numbered records remain intact.
2. Use exact FAISS search by default. Classify Arabic topic questions with local rules. Keep two candidate articles for focused questions or definitions, three for explanations, alternatives or lists, and four for multi-part questions. A distinctive Arabic term with only one matching document can add one article to the adaptive route. This is a heuristic and can add noise. Check `candidate_articles`, `context_articles` and `lexical_addition` when diagnosing retrieval.
3. For long definition lists with a matching heading, retain the introduction and the complete entry. The UI can still display the original article. Whole provisions remain available for other topics.
4. Generate concise JSON claims tied to paragraph IDs. Python extracts quotations and checks the references, numbers, repeated questions and copied instructions. A separate call to the generator labels support and relevance for each claim. Only retain a filtered answer if the reviewer considers the remaining statements complete. Rebuild citations using only retained claims.
5. Each draft gets a schema with exactly one required decision per claim ID. Review order can vary. Missing, extra and duplicate keys fail validation. There is one shared correction budget. A malformed review retries verification alone, preserving the draft. An incomplete answer with dropped claims retains the supported, relevant statements and requests a patch. The combined answer must pass another full review. An explicit abstention ends processing. Repeating the same normalized claims, even with different citation numbers or a different order, stops the retry before another model vote. The check cannot detect arbitrary paraphrases.
6. Only accepted and direct responses enter the 32-entry answer cache. Each process caches 128 embeddings and serves two concurrent requests. A generated answer normally takes two chat calls, with up to four when retrying.

The default is `retrieval_mode="adaptive"`. Use `"hybrid"` for BM25 and reciprocal rank fusion. When a distance cutoff is enabled, adaptive retrieval skips the distinctive-term supplement and can fall back to hybrid search when all dense hits miss the cutoff and BM25 has hits.

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/ShaimaHamdan/labor-law-rag.git
cd labor-law-rag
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
pip install -r requirements.txt
```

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

The application requires the processed document data, FAISS index, and locally available Ollama models.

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
python -m evaluation.benchmark --mode offline
```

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

The short answers run covers ten topic regressions, two direct lookups and two negatives. It writes `evaluation/answers_quick_v4.json`. The full default run writes `evaluation/answers_v4.json` and preserves prior outputs. The hybrid comparison has its own filename. The optional `--save-raw` flag keeps drafts and verifier outputs in local evaluation files. Treat them as sensitive. They are ignored by Git and never included in the web response.

### V4 timing and model comparisons

Start with the default Qwen model and host for a comparable run. The answer budget varies by intent from 256 tokens for focused requests to 1,280 for lists. Look at `length_stops` before tightening budgets. Output token counts and generation rates are recorded separately for drafts and reviews when provided by Ollama. The `verification_only_retries` counter excludes draft regeneration.

These optional commands isolate local connection and model differences.

```cmd
python -m evaluation.connection
python -m evaluation.benchmark --mode answers --quick --ipv4
python -m evaluation.benchmark --mode answers --quick --model MODEL_TAG
```

The connection probe alternates host order for 70 matched pairs after priming both clients. It checks vector consistency and writes `evaluation/connection_v4.json`. It measures embeddings in isolation. The default endpoint remains localhost. Use the IPv4 run to compare full requests. Replace MODEL_TAG with another installed, local, structured-output-capable Ollama chat tag. Changing this flag changes both the writer and its internal reviewer. Compare final answers with the same independent reviewer. Separate output filenames preserve the default run.

### Reading the reports

- Startup probes are excluded from aggregate metrics. Check `initial_state` for model residency before interpreting the first call as cold. Rerun after a fresh Ollama start for a cold measurement. Timed cases bypass the answer cache. The embedding cache is cleared after warmup.
- For answers, `found` and top-level ranking metrics measure citations. The nested `retrieval` metrics use candidates from that same request. Hit@1 and Precision@1 coincide with one returned position. The six negative controls contribute to abstention metrics only.
- Each attempt records stage times and a reason, e.g. `model_abstention`, `invalid_draft`, `unknown_paragraph`, `unsupported_claim` or `incomplete`. Rejections count attempts. Outcomes count questions. Inspect both before attributing a failure to retrieval.
- Faithfulness averages the fraction of supported statements per judged draft. Answer relevancy averages the per-draft fraction of on-topic claims. These metrics include rejected drafts and retries. Both are null without valid verdicts. These are self-assessments by the same model and require human review. Coverage, abstention and citation retrieval must be interpreted alongside them.

- `embedding_profile` separates cache hits from Ollama calls and records client time, model load time, total server time, prompt evaluation time and token count where available. Server timings can overlap. The client minus server difference includes serialization and scheduling. It does not isolate network delay.
- `context_char_reduction` counts source characters, excluding prompt wrappers. `reference_citation_precision` measures the share of cited article IDs in the provisional labels. Neither measures legal correctness.

### Local regression checks

If you have the earlier reports, replay candidate selection and compare retry signatures without calling Ollama.

```cmd
python -m evaluation.replay evaluation/dense.json evaluation/answers_quick_v2.json
```

The replay uses saved candidate IDs and the current corpus. It cannot measure new answer quality or inference latency. These are development cases. Validate on separate questions before making general performance claims.

### Optional review with a second model

After timing, choose a locally installed Arabic-capable chat model distinct from the generator. Replace `MODEL_TAG` with its exact tag from `ollama list`. No model is downloaded by this command.

```cmd
python -m evaluation.independent evaluation/answers_quick_v4.json --judge MODEL_TAG
```

The command checks that the installed tags have different digests. It writes a separate `_review.json` beside the input. The reviewer sees the question, final answer, citations and reference texts without prior verdicts or drafts. It scores answered topics only and reports abstentions separately. A different digest does not guarantee independent errors. Have a qualified reviewer assess high-impact decisions.

## Settings and updates

In `src/config.py`, enable `quotes_only` for verbatim evidence or `rewrite` for question rewriting when BM25 has no matches. Set `max_distance` only after calibrating squared L2 distances on labeled queries. Optional reranking requires `pip install sentence-transformers` and a local multilingual cross-encoder directory in `reranker_path`.

The bundled index is exact Flat L2. Stop the app before changes. Back up metadata and index together, review updated headings and the article map, then run `python build_faiss.py` from prepared chunks. Use `python build_faiss.py --index hnsw` for an approximate index experiment. Restart after rebuilding to clear caches. If interrupted, restore both files together. The corpus uses one record per title. Dates and legal currency require independent verification.

## Author

**Shaima Alharbi**

Data Science | Artificial Intelligence | Generative AI | NLP

GitHub: [ShaimaHamdan](https://github.com/ShaimaHamdan)

---

*This project was developed as an applied exploration of Retrieval-Augmented Generation, Arabic NLP, vector search, and locally hosted Large Language Models.*
