# AI Engineering Assistant for Technical PDFs

A **RAG-based assistant** for technical documents: regulations, test protocols, specs and
papers. Upload a PDF; the system indexes it with page-level metadata, retrieves passages
with **hybrid search (dense + BM25) on Qdrant plus cross-encoder reranking**, and a local
LLM answers **with explicit source citations**. Everything runs locally, so documents
never leave your machine.

**Who it's for:** engineers who need grounded, citation-backed answers out of dense PDFs
without hunting through pages. The reference use case is **automotive safety
regulation**: retrieval is evaluated on seven Euro NCAP assessment and test protocols.
Questions like "Which impact speed range gives a yellow result in a CCRs test?" hinge on
specific thresholds, table values and scenario codes spread over hundreds of
near-identical pages. On those, embedding search alone misses the right page for about
1 question in 5; the full pipeline misses 3 of 83.

---

## Quick Start

**Docker (FastAPI):**
```
docker compose up --build
```
Starts the API at `http://localhost:8000` (docs at `/docs`) plus a Qdrant server. Needs
an OpenAI-compatible LLM server (e.g. LM Studio) on your host. See
[API & Docker](docs/api.md).

**Local Python (Streamlit UI):**

1. Create a virtual environment and install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Run an instruct model (e.g. Llama 3 8B) in **LM Studio** with its OpenAI-compatible
   server enabled (default `http://127.0.0.1:1234/v1`).
3. Optionally copy `.env.example` to `.env` to change settings (see
   [Configuration](#configuration)); all have working defaults.
4. Launch the app from the project root and open `http://localhost:8501`:
   ```
   export PYTHONPATH=.            # PowerShell: $env:PYTHONPATH="."
   streamlit run src/ui/app.py
   ```

## Usage

1. **Upload a PDF.** It is parsed page by page, chunked with metadata and indexed.
2. **Ask a question,** typed or recorded with **Ask by voice** (the transcript lands in
   the question box so you can correct it), then click **Generate Insight**.
3. **Check the sources.** **View Source Citations** lists every supporting passage with
   `[Source: file.pdf, Page: n]` (marked **· Table** for table chunks). The footer shows
   latency and evidence count.
4. **Start fresh** with **Clear Vector Database** in the sidebar.

---

## Features

- **PDF ingestion with page metadata:** every chunk keeps its file name and page.
- **Boilerplate removal:** running headers/footers, page numbers and front matter (cover,
  table of contents) are dropped before chunking.
- **Table-aware parsing:** tables are converted to markdown; long ones are split into
  row groups that repeat the header, never mid-row.
- **Hybrid retrieval (default):** dense search and BM25, fused with Reciprocal Rank
  Fusion, so acronyms, test codes and thresholds that embeddings blur are still found.
- **Cross-encoder reranking:** re-scores the fused top-20. On the Euro NCAP benchmark
  the full pipeline lifts recall@5 from 0.78–0.80 (dense only) to 0.90–0.93.
- **Voice questions:** local speech-to-text with Whisper, in the UI or via `POST /ask-audio`.
- **Cited answers from a local LLM:** any OpenAI-compatible server, e.g. LM Studio.
- **Robust LLM client:** detects LM Studio's broken-model state and can reload the model.
- **Validated configuration:** one typed `Settings` class; bad values fail at startup.

## Architecture

```mermaid
flowchart LR
    A[PDF] --> B[Parse + clean] --> C[Chunk] --> D[Embed] --> E[(Qdrant)]
    C --> B2[(BM25)]
    Q[Question] --> E & B2
    E & B2 --> F[RRF fusion] --> R[Cross-encoder rerank] --> H[Local LLM] --> I[Answer + citations]
```

Modules and data flow in detail: [docs/architecture.md](docs/architecture.md).

## Results

Retrieval on 83 Euro NCAP questions, k = 5, chunk size 1024 (default):

| retriever | recall@5 | mrr@5 | ndcg@5 |
|---|---|---|---|
| dense         | 0.777 | 0.674 | 0.692 |
| hybrid        | 0.886 | 0.738 | 0.763 |
| **hybrid+rerank** | **0.940** | **0.845** | **0.857** |

- Hybrid + reranking wins at every chunk size: recall +0.13–0.16 and MRR +0.14–0.17 over
  dense search.
- Tables gain most from reranking: MRR on table questions rises from 0.62 to 0.90.
- Larger rerankers rank better (gte-reranker-modernbert-base: recall 0.958, MRR 0.891) but are
  about 8× slower on CPU, so the small MiniLM-L6 stays the default
  ([comparison](docs/evaluation.md#reranker-comparison)).
- A better embedder (bge-small-en-v1.5 or bge-m3) lifts dense-only recall from 0.78 to
  0.87–0.89, but with BM25 and the reranker on, all three embedders score within one
  question of each other ([comparison](docs/evaluation.md#embedding-model-comparison)).
- The clear gap is questions spanning two sections (recall 0.75 at chunk size 1024).
  Query decomposition doesn't close it with Llama 3 8B
  ([results](docs/evaluation.md#query-decomposition)), so it's off by default.

Answers from Llama 3 8B on the same 83 questions, graded against reference answers by a
Mistral 7B judge: **correctness 0.84**, and citation accuracy 0.81 (share of cited pages
that are labelled answer pages).
Text questions score 0.92 and tables 0.60, up from 0.43 after decoding symbol-font signs
such as `≥` and telling the model how to read band tables.

Full method, all chunk sizes, breakdowns and caveats: [docs/evaluation.md](docs/evaluation.md).

---

## Configuration

All settings live in one `Settings` class (`src/config.py`), shared by the Streamlit
app, the API and the evaluation. Set them as environment variables, in a `.env` file
(template: `.env.example`), or via `docker run -e`. Invalid values stop the app at
startup with a validation error.

| Variable | Default | Purpose |
|---|---|---|
| `CHUNK_SIZE` | `1024` | Characters per chunk (best MRR in the [benchmark](docs/evaluation.md)) |
| `CHUNK_OVERLAP` | `256` | Overlap between neighbouring chunks; must be smaller than `CHUNK_SIZE` |
| `STRIP_BOILERPLATE` | `true` | Remove running headers/footers and page numbers before chunking |
| `SKIP_FRONT_MATTER` | `true` | Skip leading cover, copyright and table-of-contents pages |
| `DATA_DIR` | `data` | Uploaded PDFs (`raw_papers/`) and the embedded vector store (`vector_store/`) |
| `LLM_BASE_URL` | `http://127.0.0.1:1234/v1` (compose: `http://host.docker.internal:1234/v1`) | OpenAI-compatible LLM endpoint |
| `LLM_API_KEY` | `lm-studio` | API key sent to the LLM server |
| `LLM_MODEL_NAME` | `meta-llama-3-8b-instruct` | Model name passed in chat requests |
| `LLM_TIMEOUT` | `300` | Seconds to wait for one answer; requests are not retried automatically |
| `LLM_AUTO_RELOAD` | `false` | Reload a model stuck in LM Studio's broken state with `lms` and retry once (LM Studio on this machine only) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `TOP_K` | `5` | Number of chunks passed to the LLM per question (the benchmark reports k = 5) |
| `VECTOR_STORE` | `qdrant` | `qdrant` or `chroma` |
| `QDRANT_URL` | unset (compose: `http://qdrant:6333`) | Qdrant server; unset = embedded Qdrant in `data/vector_store` |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` (dense + BM25 + RRF) or `dense` |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder for hybrid mode; `none` disables reranking |
| `CANDIDATE_K` | `20` | Candidates each retriever contributes before fusion and reranking |
| `QUERY_DECOMPOSITION` | `false` | Split multi-part questions into sub-questions with the LLM, one retrieval each (experimental; didn't help in the benchmark) |
| `ASR_MODEL` | `openai/whisper-base` | Whisper checkpoint for spoken questions |
| `ASR_LANGUAGE` | `en` | Spoken language; `none` lets Whisper detect it |
| `ASR_MAX_SECONDS` | `60` | Longest accepted recording |

---

## Documentation

| Page | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Pipeline stages, ingestion details, key modules |
| [API & Docker](docs/api.md) | Running with Docker, endpoints, error responses |
| [Evaluation](docs/evaluation.md) | Euro NCAP testset, metrics, full results and breakdowns, citation accuracy, answer correctness, RAGAS |
| [Experiments](docs/experiments.md) | Boilerplate-removal ablation, spoken questions with Whisper |
| [Troubleshooting](docs/troubleshooting.md) | LM Studio broken-model state, integrated-GPU crashes |
| [Design & Roadmap](docs/design.md) | Design choices, limitations, future work |
