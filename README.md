# Saudi Labor Law RAG

Ask a question in Arabic, inspect the cited paragraphs and open the original ministry page. This local Flask application searches **249 article records** from a snapshot of the Saudi Labor Law. It handles direct lookups, comparisons and questions in everyday Arabic.

**[Run locally](#run-locally) · [Benchmark](#retrieval-benchmark) · [Evaluation guide](docs/evaluation.md) · [Results CSV](docs/benchmark.csv)**

## Try it in Arabic

| Question | What to inspect |
| --- | --- |
| نص المادة 107 | Open the full text of the overtime article and follow its link to the ministry website. |
| ما مدة التجربة وهل يجوز تكرارها؟ | Check which source covers the length of probation and which covers a second probation period. |
| هل أقدر آخذ إجازة بدون أجر؟ | See how the app matches a question in everyday Arabic to the provision on unpaid leave. |
| هل يحق لي التغيب للبحث عن وظيفة خلال فترة الإشعار؟ | Look for the conditions attached to time off for job hunting during the notice period. |
| كيف أطلب شهادة خدمة بعد نهاية العقد؟ | Check what information the cited article says a service certificate should include. |

For the four topic examples, the app can quote complete paragraphs from the retrieved articles when each part of the question has a clear match. This preserves conditions and exceptions in the source. Questions with extra facts or ambiguous matches go through generation and review, which may withhold an answer.

Try `نص المادة 107`, then enter `اشرحها باختصار` in the follow-up field. Use the main search box to start a new topic.

Try `وش حقوقي إذا خلص عقدي؟` or `ايش حقوق العامل عن انتهاء العمل؟`. The app searches separately for final pay, the end-of-service benefit, unused leave and service documents. Each summary links to its source. Choose `لو استقلت؟` to see the resignation provisions and exceptions. A shorter question such as `وش حقوقي؟` prompts you to specify the situation.

> **Research prototype.** The local snapshot includes inactive entries and may miss amendments. Check the [Ministry of Human Resources and Social Development](https://www.hrsd.gov.sa/) and the current official text before relying on an answer. Avoid personal details. This application does not provide legal advice.

## Retrieval benchmark

On the same **70 Arabic topic questions**, V2 ranked a reference article first for **66 questions**, up from **58** with the original retriever. A separate set of **249 lookups** checks whether a request for a specific article returns that record.

| Test | Metric | Original | V2 |
| --- | --- | ---: | ---: |
| Topic questions | Hit@1 | 58/70 (82.86%) | **66/70 (94.29%)** |
| Topic questions | Mean Recall@5 | 90.71% | **98.57%** |
| Topic questions | All references in the first five | 63/70 | **69/70** |
| Topic questions | MRR@5 | 0.8690 | **0.9643** |
| Topic questions | nDCG@5 | 0.8770 | **0.9693** |
| Article numbers | Hit@1 | 10/249 (4.02%) | **249/249 (100%)** |

V2 gained ten first-place hits and lost two. In one loss, the search found the expected article at rank four, but context selection discarded it before reranking. [See both regressions and the timing data](docs/evaluation.md#where-v2-lost-a-first-place-hit).

The comparison ends **before answer generation**. Topic labels are provisional. Number prompts come from the lookup map itself, so the 100% result measures routing consistency. The original report came from Windows and the V2 run used Linux with separate warm-up calls. Run both on one host before estimating a speedup.

## How V2 selects evidence

```mermaid
flowchart TD
    Q[Arabic question] --> R{Request type}
    R -->|Article text| N[Look up the article number]
    R -->|Supported incident| I[Check roles and matching clauses]
    R -->|General topic| D[Embed the question and search FAISS]
    R -->|Explicit comparison| C[Retrieve the requested articles]
    D --> P[Select context and rerank]
    P --> M{Clear match for every part of a supported topic?}
    M -->|Yes| X[Quote the matching paragraphs with citations]
    M -->|No| G[Draft and check cited claims]
    C --> B{Reviewed summary matches the revision?}
    B -->|No| G
    B -->|Yes| S[Show the summary with sources]
    I --> E[Quote the evidence or ask for clarification]
    N --> T[Show the article text]
    G --> A[Show supported claims or abstain]
```

- **Retrieval.** The default adaptive route uses Qwen3 embeddings and an exact FAISS Flat L2 index. A context planner selects articles and an optional multilingual cross-encoder reranks them. A separate hybrid mode combines BM25 and dense rankings.
- **Everyday Arabic.** The search layer normalizes common phrases and keeps the original question for generation and verification. For supported [end-of-service questions](src/settlement.py), BM25 retrieves each topic separately. The app checks the article number and complete text against the reviewed revision and, when installed, scores each match with the cross-encoder. If a required source fails a check, the app withholds the overview. Specific disputes and personal calculations stay on the general path.
- **Verification.** Qwen3 drafts claims linked to paragraphs. The engine checks references and quantities, reviews support and completeness, and allows one correction. An optional natural language inference model checks each generated claim against its evidence.
- **Reviewed summaries.** The general comparison of articles 77 and 80 uses [revision-checked wording](src/article_briefs.py). The [web follow-up logic](src/conversation.py) checks the source and clause before displaying either supported incident summary. The interface separates general guidance from the cited text.

## Run locally

Use Git, Python 3.12 and [Ollama](https://ollama.com/). The repository includes the metadata and FAISS index.

### 1. Prepare the environment

For a new checkout in **Windows Command Prompt**, run

```cmd
git clone https://github.com/ShaimaHamdan/labor-law-rag.git
cd labor-law-rag
python -m venv venv
venv\Scripts\activate.bat
```

On Linux or macOS, activate with `source venv/bin/activate`. For an existing checkout, stop the local app, switch to `main` and run `git pull --ff-only origin main`. Reuse your existing virtual environment.

### 2. Install the models and launch

Start Ollama, then run these commands from the project root.

```cmd
python -m pip install -r requirements-v6.txt
python -m src.local_models
ollama pull qwen3-embedding:0.6b
ollama pull qwen3:8b
python app/app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). Ollama uses `127.0.0.1:11434` by default. Skip the pulls if `ollama list` already shows both tags.

V2 uses the existing model bundle. The installer verifies about 490 MB of pinned ONNX and tokenizer files in `.models/v6/`. For a lightweight setup, install `requirements.txt` and skip `src.local_models`. That omits neural reranking and entailment checks. To test an article lookup without starting Ollama, run `python rag_query.py "نص المادة ٨٠"`.

## Test and reproduce

```cmd
python -m unittest discover -s tests
python -m evaluation.adversarial
python -m evaluation.examples
python -m evaluation.dialect
python -m evaluation.compare --csv comparison.csv
```

With Ollama running, `python -m evaluation.examples` checks the **five examples above** through the local web endpoint. It checks the final response, article IDs, citations and quoted text. It does not start a web server or save the response.

`python -m evaluation.dialect` checks 21 colloquial and formal questions through the same endpoint, including the sources returned for each answer. These are regression checks for supported phrasings. The retrieval benchmark above uses a separate question set.

The comparison command runs both retrieval systems on your machine and exports aggregate metrics. It requires the two Ollama tags above. See the [evaluation guide](docs/evaluation.md) for offline checks, saved reports, generation tests, model revisions and index maintenance.

## Author

**Shaima Alharbi** · [@ShaimaHamdan](https://github.com/ShaimaHamdan)
