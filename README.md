
# AI Engineering Assistant for Technical PDFs

This project is a **RAG-based assistant** for research papers and technical documents.  
Users upload a PDF, the system builds a semantic index with page‑level metadata, and a local LLM generates answers **with explicit source citations**.

The goal is to move from a quick RAG demo to a **hardened, observable assistant** that surfaces verifiable insights instead of opaque answers.

**Who it's for:** researchers, students, and engineers who need grounded, citation-backed
answers out of dense PDFs (papers, specs, internal docs) without manually hunting through
pages — running fully locally, so documents never leave your machine.

---

## Quick Start

**Docker (recommended):**
```
docker compose up --build
```
Starts the FastAPI service at `http://localhost:8000` (docs at `/docs`). Requires an
OpenAI-compatible LLM server (e.g. LM Studio) running on your host machine — see
[Running with Docker](#running-with-docker-fastapi) for details.

**Local Python (Streamlit UI):**
```
pip install -r requirements.txt
python -m streamlit run src/ui/app.py
streamlit run src/ui/app.py
```
See [Getting Started](#getting-started) below for `PYTHONPATH` setup and LLM server config.

---

## Features

-  **PDF ingestion with page metadata**  
  - Parses PDFs page‑by‑page and preserves `source` (file name) and `page` for each chunk.
  - Uses a `RecursiveChunker` to create overlapping text chunks suitable for semantic search.

-  **Table-aware parsing**  
  - Detects tables on each page (`pdf_loader._extract_tables`, via PyMuPDF's table finder) and converts them to markdown, preserving row/column structure that plain text extraction would flatten.
  - `RecursiveChunker.chunk_page()` keeps each detected table as its own whole chunk instead of splitting it mid-row, so results tables, spec sheets, and comparison tables stay queryable.

-  **Semantic retrieval over ChromaDB**  
  - Embeddings via `sentence-transformers/all-MiniLM-L6-v2`.
  - Persistent ChromaDB index (HNSW cosine) with upsert and metadata filtering for future extensions.
-  **Local LLM question answering**  
  - `LLMClient` talks to a locally hosted instruction model (e.g. Llama 3 8B in LM Studio) via HTTP.
  - Prompts built from a system instruction (`SYSTEM_PROMPT`) plus a formatted context containing page‑level citations.

-  **Trust & transparency**  
  - Every retrieved chunk is tagged with `[Source: <file>, Page: <n>]` (or `[Table: <file>, Page: <n>]` when the answer draws on a detected table) and passed into the LLM context.  
  - The UI exposes all supporting passages under “View Source Citations” — each marked **· Table** when applicable — so users can manually verify answers.

- **Basic observability**  
  - Pipeline logs retrieval size, context length, and end‑to‑end latency in milliseconds.
  - Streamlit footer displays `Latency` and `Evidence Count` for each query.

---

## Architecture

```mermaid
flowchart TD
    A[PDF upload] --> B["Page-wise parsing<br/>pdf_loader.load_pdf_pages"]
    B --> C["Recursive chunking + metadata<br/>RecursiveChunker"]
    C --> D["Embeddings<br/>Embedder → MiniLM"]
    D --> E["Vector store<br/>ChromaRetriever → Chroma PersistentClient"]
    E --> F["Retrieval<br/>top-k by cosine, metadata preserved"]
    F --> G["Prompt construction<br/>SYSTEM_PROMPT + formatted context"]
    G --> H["Local LLM<br/>LLMClient → LM Studio / OpenAI-compatible server"]
    H --> I["Streamlit UI or FastAPI<br/>answer + citations"]
```

### Key modules

- `src/ingestion/pdf_loader.py`  
  - `load_pdf_pages(path)`: returns a list of `{text, tables, page, source}` dicts for downstream chunking — `tables` is a list of markdown-formatted tables detected on that page.

- `src/preprocessing/chunker.py`  
  - `RecursiveChunker.chunk_text()`: splits long pages into overlapping chunks while carrying over document metadata (`doc_id`, `page_number`, `file_name`).
  - `RecursiveChunker.chunk_page(page_data)`: the entry point used by ingestion — chunks narrative text as above, and adds each detected table as its own unsplit chunk tagged `content_type="table"`.

- `src/embeddings/embedder.py`  
  - Wraps `sentence-transformers` to embed lists of texts for both documents and queries.
- `src/retrieval/retriever.py`  
  - `ChromaRetriever`: persistent Chroma client with `upsert` and metadata‑aware `query()`.
  - Hybrid search: when `query()` gets the raw question as `query_text`, it fuses dense (embedding) and BM25 (keyword) rankings with Reciprocal Rank Fusion, so exact technical terms are found even when they're buried in long chunks.
  - Can format results into a context string with built‑in source annotations.

- `src/llm/prompts.py`  
  - `SYSTEM_PROMPT`: instructs the model to answer *only* from the provided context and to stay concise.  
  - `build_user_prompt(question, context)`: builds the user message sent to the LLM.

- `src/llm/client.py`  
  - `LLMClient`: HTTP client for a local LLM endpoint (e.g. LM Studio), returning structured responses used by the pipeline.

- `src/rag_pipeline/pipeline.py`  
  - `RAGConfig`: configuration for embedding model, LLM model id, vector store path, `top_k`, temperature, hybrid retrieval (`hybrid`, `rrf_k`), and cross-encoder reranking (`rerank_model`, `rerank_top_n`, `rerank_min_score`).
  - Each embedding model gets its own Chroma collection (`papers__<model>`), so switching models never mixes incompatible vectors.
  - `RAGPipeline.index_chunks(chunks)`: embeds chunks and upserts them into Chroma with full metadata. 
  - `RAGPipeline.answer(question)`:  
    - embeds question → retrieves top‑k chunks → formats traceable context → calls LLM → returns answer, citations, latency, retrieval count.

- `src/ui/app.py`  
  - Streamlit front‑end: upload PDF, trigger indexing, ask questions, inspect sources and metrics.

---

## Getting Started

### 1. Install dependencies

Create and activate a virtual environment, then install requirements:

```
pip install -r requirements.txt
```

Requirements include:

- `streamlit`
- `sentence-transformers`
- `chromadb`
- `requests` (or `httpx` depending on your LLM client)
- `pymupdf` (for PDF parsing)

### 2. Start your local LLM server

Run Llama 3 (or another instruct model) in a tool like **LM Studio** and expose an HTTP endpoint matching the configuration in `src/llm/client.py` and `config/model.yaml`.

Update `config/model.yaml` if needed:

```
embedding_model: "BAAI/bge-small-en-v1.5"
llm_model: "llama-3-8b-local"
max_context_tokens: 3000
temperature: 0.1
top_k: 10            # candidate pool for reranking
rerank_model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
rerank_top_n: 3      # passages actually sent to the LLM
```

### 3. Launch the Streamlit app

From the project root:

```
export PYTHONPATH=.
streamlit run src/ui/app.py
```

On Windows (PowerShell):

```
$env:PYTHONPATH="."
streamlit run src/ui/app.py
```

Open the printed URL (typically `http://localhost:8501`).

---

## Usage

1. **Upload a PDF**  
   - Use the file uploader in the main page to upload a research paper or technical report.  
   - The app parses it page‑wise, chunks text with metadata, and indexes all chunks into Chroma.
2. **Ask a question**  
   - Enter a question such as “What is the main contribution of this paper?” or “How do they evaluate their method?”.  
   - Click **Generate Insight** to run retrieval + generation.

3. **Inspect answer and sources**  
   - The **Analysis** section shows the synthesized answer from the LLM.
   - Open **View Source Citations** to see every supporting passage with `[Source: file.pdf, Page: n]` and a snippet, allowing manual verification. 
   - At the bottom, check metrics: `Latency` and `Evidence Count`.

4. **Maintenance**  
   - Use the sidebar button **Clear Vector Database** to wipe the Chroma index if you want to start fresh with different documents.

---

## Running with Docker (FastAPI)

For a containerized, one-command deployment, `src/api/main.py` exposes the same
RAG pipeline as a FastAPI REST API instead of the Streamlit UI.

### 1. Start your local LLM server

Same as above: run LM Studio (or another OpenAI-compatible server) on your
**host machine** on port 1234. The container reaches it via
`host.docker.internal`, which Docker Desktop (Mac/Windows) resolves
automatically; `docker-compose.yml` adds the Linux equivalent
(`extra_hosts: host-gateway`) so this works cross-platform. Make sure your
LLM server is configured to accept connections beyond localhost if it binds
only to `127.0.0.1` by default.

### 2. Run it

```
docker compose up --build
```

That's it — this builds the image and starts the API on `http://localhost:8000`.
Uploaded PDFs and the Chroma index persist to `./data` on the host via a
volume mount, so they survive container restarts.

### 3. Use the API

```
# Health check
curl http://localhost:8000/health

# Upload and index a PDF
curl -X POST http://localhost:8000/upload -F "file=@data/raw_papers/Provence.pdf"

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main contribution of this paper?"}'

# Clear the vector store
curl -X DELETE http://localhost:8000/clear
```

Interactive API docs are available at `http://localhost:8000/docs`.

### Configuration

All of these can be overridden as environment variables (e.g. in a `.env`
file read by `docker-compose.yml`, or via `docker run -e`):

| Variable | Default | Purpose |
|---|---|---|
| `LLM_BASE_URL` | `http://host.docker.internal:1234/v1` | OpenAI-compatible LLM endpoint |
| `LLM_API_KEY` | `lm-studio` | API key sent to the LLM server |
| `LLM_MODEL_NAME` | `meta-llama-3-8b-instruct` | Model name passed in chat requests |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model |
| `TOP_K` | `10` | Candidate chunks retrieved per question (hybrid BM25 + dense, RRF-fused) |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder that reranks the candidates (empty string disables reranking) |
| `RERANK_TOP_N` | `3` | Reranked passages sent to the LLM |
| `RERANK_MIN_SCORE` | `0.0` | Drop passages scoring below this (the best passage is always kept) |

---

## Evaluation

`src/evaluation/run_eval.py` sweeps chunk size × retrieval mode (`dense`, `hybrid`,
`hybrid_rerank`) against a small hand-labeled test set (`data/testset.json`, 20
questions with reference answers across 5 papers in `data/raw_papers`),
re-indexing the documents for each configuration and measuring retrieval quality
with precision/recall/MRR@k (`src/evaluation/retrieval_metrics.py`). It uses the
same `RAGPipeline.retrieve()` code path as the app.

```
python -m src.evaluation.run_eval --testset data/testset.json --k 5
```

Earlier retrieval-only results (MiniLM dense retriever, before hybrid search and
reranking were added; k=5):

| chunk_size | precision@5 | recall@5 | mrr@5 | n_questions |
|---|---|---|---|---|
| 256  | 0.11 | 0.55 | 0.381 | 20 |
| 512  | 0.05 | 0.25 | 0.167 | 20 |
| 1024 | 0.05 | 0.25 | 0.114 | 20 |

Smaller chunks retrieve the correct page more reliably: at chunk_size 256,
more distinct chunks fit into the top-5 results, so the passage containing
the answer is less likely to get crowded out by a larger neighboring chunk.
Based on this, **256 is the recommended `chunk_size`** for this document set,
trading off some context length per chunk for retrieval accuracy.

### Generation metrics (RAGAS)

Passing `--with-generation` also generates an answer per question (from the top
`--gen-k` passages, 3 by default, like the app) and scores it with
`RagasEvaluator` (`src/evaluation/generation_metric.py`, ragas ≥ 0.4.4):

| Metric | Compares | Meaning |
|---|---|---|
| `faithfulness` | answer ↔ retrieved passages | share of the answer's claims supported by the context (hallucination check) |
| `answer_relevancy` | answer ↔ question | does the answer address the question |
| `answer_correctness` | answer ↔ `ground_truth` | factual overlap with the reference answer |

Answers that are pipeline errors (e.g. the LLM server was unreachable) are excluded,
and judge failures are reported as `n_scored` / `n_judge_failures` rather than as zeros.
Per-question scores are written to `<out>_generation_detail.csv`.

The judge is GPT-4o-mini by default (needs `OPENAI_API_KEY` with credits). Keep runs
small with `--chunk-sizes`, `--retrievers` and `--limit`:

<!-- Change: Restore line continuations in the eval commands (they were collapsed onto one line). -->
```
python -m src.evaluation.run_eval --testset data/testset.json --with-generation \
    --chunk-sizes 800 --retrievers hybrid_rerank --limit 5
```

Any OpenAI-compatible server can be the judge instead, e.g. LM Studio (free, but an
8B local judge is slow and less reliable than GPT-4o-mini):

```
python -m src.evaluation.run_eval --testset data/testset.json --with-generation \
    --chunk-sizes 800 --retrievers hybrid_rerank --limit 3 \
    --judge-base-url http://127.0.0.1:1234/v1 --judge-model meta-llama-3-8b-instruct \
    --judge-embedding-model text-embedding-nomic-embed-text-v1.5
```

---

## Design Choices & Limitations

- **Local‑first**: The system is designed to work with a locally hosted LLM, which improves data privacy but shifts responsibility for hardware/latency to the user.
- **Retrieval pipeline**: hybrid BM25 + dense (bge-small) retrieval fused with RRF, then cross-encoder reranking down to the 3 most relevant passages. Repeated page headers/footers are not yet stripped before chunking.  
- **Page‑level, not sentence‑level citations**: Metadata tracks pages and file names; within‑page highlighting is not yet implemented.  
- **Table detection is heuristic**: PyMuPDF's table finder works well on simple bordered tables but can miss or fragment complex multi-row-group tables, and occasionally misfires on figures/charts. Detections with fewer than 2 rows or columns are filtered out, but this is not a full layout-analysis solution — verify table-derived answers (tagged `Table` in citations) against the source.
- **Model quality**: Answer quality depends heavily on the local model; small models can hallucinate, especially on very technical content.

These constraints are documented deliberately to encourage **trustworthy use** and make the project easy to extend in future iterations.

---

<!-- Change: Replace "Future Work" with a roadmap status table and an open-issues list,
     auditing the repo against the target design: a hybrid multimodal RAG pipeline for
     technical manuals (layout-aware ingestion, hybrid retrieval + reranking, query
     decomposition, diagram retrieval, ablation-based evaluation). -->
## Roadmap Status

The target design is a **hybrid multimodal RAG pipeline for technical manuals**
(engineering specs, API docs, scientific manuals): text-only RAG breaks tables,
loses equations and ignores diagrams, and each of those failure modes is a
measurable research hypothesis. Current state against that design:

| Area | Target | Status | Today |
|---|---|---|---|
| Document parsing | Layout-aware parser (Docling / Marker / Nougat) → Markdown with LaTeX and tables | **Partial** | PyMuPDF plain text; tables via `find_tables()` → Markdown ([pdf_loader.py](src/ingestion/pdf_loader.py)) |
| Formulas | Preserved as LaTeX | **Not started** | Equations come out as garbled Unicode |
| Diagrams | VLM captions or page-image retrieval (ColPali) | **Not started** | Figures ignored |
| Chunking | Markdown-header + semantic chunking | **Not started** | Character-based recursive splitting ([chunker.py](src/preprocessing/chunker.py)) |
| Embeddings | `BAAI/bge-m3` (dense + sparse + multi-vector) | **Partial** | `BAAI/bge-small-en-v1.5` (dense only) |
| Vector DB | Qdrant (native hybrid) or Chroma | **Done** | Chroma, persistent, one collection per embedding model |
| Hybrid retrieval | BM25 + dense | **Done** | BM25 + dense fused with RRF ([retriever.py](src/retrieval/retriever.py)) |
| Reranking | Cross-encoder over top-20 | **Done (lighter)** | `ms-marco-MiniLM-L-6-v2` over top-10 → best 3 ([reranker.py](src/retrieval/reranker.py)) |
| Agentic RAG | Query decomposition, cross-section synthesis | **Not started** | Single retrieve → generate pass |
| Orchestration | LangGraph / LlamaIndex | **Not started** | Plain Python pipeline + LM Studio |
| Golden dataset | 50–100 Q&A, tagged with page, section and modality | **Partial** | 20 Q&A, page-level labels only ([testset.json](data/testset.json)) |
| Ablations | Naive → layout-aware → hybrid → hybrid + rerank | **Partial** | `run_eval.py` covers dense / hybrid / hybrid_rerank; no parser dimension |
| Error isolation | Parsing errors vs retrieval errors | **Not started** | — |
| Retrieval metrics | Recall@K, MRR, NDCG | **Partial** | Precision@K, Recall@K, MRR; no NDCG |
| Generation metrics | RAGAS faithfulness, answer relevance, citation accuracy | **Partial** | Faithfulness, answer relevancy, answer correctness implemented; citation accuracy missing; full sweep not yet run |

---

## Open Issues

### Ingestion & parsing

1. **No layout-aware parser.** `page.get_text("text")` loses reading order on multi-column pages. Add a Docling or Marker loader behind the same `load_pdf_pages()` interface so the two can be compared in ablations.
2. **Equations are destroyed.** Math comes out as unusable Unicode, e.g. the Euro NCAP KPI formula (PDF page 10) becomes `𝐾𝑃𝐼𝐷𝑖𝑠𝑡𝑎𝑛𝑐𝑒 = 𝐷𝑐𝑜𝑟𝑟𝑒𝑐𝑡 ⁄ 𝐷𝑡𝑜𝑡𝑎𝑙`. Needs a parser that emits LaTeX (Nougat / Marker).
3. **Figures and diagrams are ignored.** There is no image extraction, VLM captioning or page-image retrieval, so questions answered only by a diagram cannot be answered.
4. **Characters are dropped during extraction.** The Euro NCAP PDF yields text like `de ctiv tion of the m ste cont ol switch` and `ep esent tive` (font-encoding issue). This motivates the parsing-vs-retrieval error study (issue 15).
5. **Repeated boilerplate is indexed.** Running headers and footers (`Euro NCAP / Version 1.2 — July 2026`) and the cover, copyright, preface and table-of-contents pages are chunked and still surface as low-relevance sources. Strip lines repeated across pages, and optionally skip front matter.
6. **Table detection is heuristic.** `find_tables()` handles simple bordered tables but can split multi-row-group tables or misfire on figures.

### Chunking

7. **Chunking is not structure-aware.** Recursive character splitting ignores headings, so a chunk loses its section title (e.g. "2.4 Road Features") and citations carry no section metadata.
8. **Inconsistent `chunk_size`.** The evaluation section recommends 256 (from the old MiniLM sweep) but the app and API use 800. Re-run the sweep with the current retrievers and pick one value.

### Retrieval

9. **BM25 lives in application memory.** The keyword index is rebuilt in-process from Chroma after each write. That's fine for a few PDFs but won't scale; consider Qdrant sparse + dense vectors or `bge-m3` sparse output.
10. **Embedding model is dense-only.** Moving to `bge-m3` would give dense, sparse and multi-vector retrieval from one model.
11. **The reranker is the lightweight option.** MiniLM was chosen for CPU speed (0.56 s vs 6.1 s per query for `bge-reranker-base`, same top-1 accuracy on 7 test questions). Compare it against `bge-reranker-large` over a top-20 pool in the ablation study.
12. **Legacy retrieval modules are broken and unused.** [Dense.py](src/retrieval/Dense.py), [Hybrid_Search_Pipeline.py](src/retrieval/Hybrid_Search_Pipeline.py), [bm25.py](src/retrieval/bm25.py) and [RRF_Fusion.py](src/retrieval/RRF_Fusion.py) target Qdrant/OpenAI and reference an undefined `SearchResult`. Delete them or fold them into the current pipeline.

### Agentic & multimodal

13. **No query decomposition.** Questions that need several sections (e.g. comparing a test speed in Chapter 2 with a limit in Chapter 3) get a single retrieval pass. Add a planner that splits the question into sub-queries, retrieves for each, and synthesises a cited answer (e.g. with LangGraph).

### Evaluation

14. **The golden dataset is too small and coarsely labelled.** It has 20 questions (target 50–100), each tagged only with document and page (no section, no text/table/formula label), and none come from the technical manual in the corpus (Euro NCAP).
15. **No parsing-vs-retrieval error isolation.** Run retrieval on raw parser output and on a manually cleaned subset of pages to measure how many failures come from extraction.
16. **Ablations are incomplete.** `run_eval.py` compares dense / hybrid / hybrid_rerank but has no parser dimension, and the new modes have not been run yet (the results table above is from the old MiniLM dense setup).
17. **Metrics are missing.** NDCG@K is not implemented, and neither is **citation accuracy** (whether the page cited in the answer is a ground-truth page; computable from `testset.json`).
18. **The RAGAS sweep has never been run.** The OpenAI judge account has no credits, and the local LM Studio judge took ~22 min for 2 samples and triggered issue 19. A GPT-4o-mini run on `--limit 5` should take minutes and cost cents.

### Runtime & tooling

19. **LM Studio cache bug.** Llama 3 8B sometimes enters a broken KV-cache state (`inconsistent sequence positions` in the server log), after which every request returns HTTP 400 until the model is unloaded and reloaded (`lms unload` / `lms load`).
20. **Answers are slow on CPU-class hardware.** About 45 s per answer on an i7-1250U with Iris Xe (prompt ~17 tokens/s, generation ~3 tokens/s). Options: a 3B model, or a machine with a discrete GPU.
21. **Streamlit app rough edges.** The page title renders twice, and the uploaded PDF is re-embedded on every rerun; chunk IDs are stable, so no duplicates, but each question costs a few extra seconds.
22. **`pyproject.toml` is misconfigured.** `dependencies` sits under `[tool.setuptools.packages.find]`, and `where = ["src"]` would install packages as `ingestion`, `rag_pipeline`… rather than `src.*`, so `pip install -e .` does not work. Run the app with `python -m streamlit run src/ui/app.py` until this is fixed.
23. **Multiple document collections.** Support separate collections (e.g. papers vs manuals) with a filter in the UI. This was carried over from the previous Future Work list.

