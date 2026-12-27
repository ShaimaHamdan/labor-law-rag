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

## Retrieval and answers

* Explicit article numbers use the title map in `src/article_numbers.json`. For example, `نص المادة ٨٠` returns the text directly. Article 79 and 79 مكرر have separate keys. Internal row IDs are not legal numbers.
* Topic searches rank the corpus independently with Arabic BM25 and FAISS. Reciprocal rank fusion combines up to 15 results per list and returns five. General search skips entries marked ملغاة in the supplied data.
* A new topic query normally makes one embedding request and one generation request. The response must include an in-range citation and an exact paragraph for each line. The application checks digits and displays the evidence with the full text available. Matching a quote cannot prove that a paraphrase is correct or complete.
* Each process caches 32 answers and 128 query embeddings in memory. The local Flask endpoint accepts two concurrent queries per process and returns HTTP 429 when busy.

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
python -m evaluation.benchmark --mode answers
```

Inspect `evaluation/<mode>.json` for ranked IDs, per-stage milliseconds where available, P50/P95/P99 and sequential throughput. The answers run includes six negative cases. Review generated answers against their sources manually. Compare topic cases separately from direct lookups. No model-backed performance gains have been measured here.

## Settings and updates

In `src/config.py`, enable `quotes_only` for verbatim evidence or `rewrite` for question rewriting when BM25 has no matches. Set `max_distance` only after calibrating squared L2 distances on labeled queries. Optional reranking requires `pip install sentence-transformers` and a local multilingual cross-encoder directory in `reranker_path`.

The bundled index is exact Flat L2. Stop the app before changes. Back up metadata and index together, review updated headings and the article map, then run `python build_faiss.py` from prepared chunks. Use `python build_faiss.py --index hnsw` for an approximate index experiment. Restart after rebuilding to clear caches. If interrupted, restore both files together. The corpus uses one record per title. Dates and legal currency require independent verification.

## Author

**Shaima Alharbi**

Data Science | Artificial Intelligence | Generative AI | NLP

GitHub: [ShaimaHamdan](https://github.com/ShaimaHamdan)

---

*This project was developed as an applied exploration of Retrieval-Augmented Generation, Arabic NLP, vector search, and locally hosted Large Language Models.*
