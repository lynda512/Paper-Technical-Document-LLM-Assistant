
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

-  **Semantic retrieval over Qdrant**  
  - Embeddings via `sentence-transformers/all-MiniLM-L6-v2`.
  - Qdrant vector store (cosine) with idempotent upserts and metadata filtering. Runs embedded (persisted to `data/vector_store`, no server needed) or against a Qdrant server via `QDRANT_URL`.
  - ChromaDB remains available as an alternative backend (`VECTOR_STORE=chroma`); both implement the same retriever interface.

-  **Hybrid retrieval with reranking (optional)**  
  - `RETRIEVAL_MODE=hybrid` runs dense search and BM25 keyword search side by side and merges them with Reciprocal Rank Fusion, so exact terms that embeddings blur (model names, symbols like `P_drop`, numbers) are still found.
  - `RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2` adds a Hugging Face cross-encoder (PyTorch) that re-scores the fused top-20 candidates before the top-k go to the LLM.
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
    D --> E["Vector store<br/>QdrantRetriever → Qdrant (embedded or server)"]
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
- `src/retrieval/qdrant_retriever.py`  
  - `QdrantRetriever` (default): Qdrant client with `add_documents()` (idempotent upsert), metadata‑filtered `query()`, `clear()` and `close()`.
- `src/retrieval/retriever.py`  
  - `ChromaRetriever`: the same interface on a persistent Chroma client, selectable with `VECTOR_STORE=chroma`.
- `src/retrieval/hybrid.py`  
  - `HybridRetriever`: wraps either vector store; dense + BM25 candidates → RRF → optional reranker. Same interface, so the pipeline is unchanged. Its BM25 index is rebuilt from the vector store on startup.
- `src/retrieval/bm25.py`, `src/retrieval/fusion.py`, `src/retrieval/reranker.py`  
  - `BM25Retriever` (keyword search), `reciprocal_rank_fusion()`, and `CrossEncoderReranker` (`transformers` sequence-classification model).

- `src/llm/prompts.py`  
  - `SYSTEM_PROMPT`: instructs the model to answer *only* from the provided context and to stay concise.  
  - `build_user_prompt(question, context)`: builds the user message sent to the LLM.

- `src/llm/client.py`  
  - `LLMClient`: HTTP client for a local LLM endpoint (e.g. LM Studio), returning structured responses used by the pipeline.

- `src/rag_pipeline/pipeline.py`  
  - `RAGConfig`: configuration for embedding model, LLM model id, vector store backend (`qdrant`/`chroma`), store path or Qdrant URL, retrieval mode (`dense`/`hybrid`), optional reranker model, `top_k`, and temperature.
  - `make_retriever(cfg)`: builds the configured vector store.
  - `RAGPipeline.index_chunks(chunks)`: embeds chunks and upserts them into the vector store with full metadata. 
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
- `qdrant-client` (and `chromadb` for the alternative backend)
- `requests` (or `httpx` depending on your LLM client)
- `pymupdf` (for PDF parsing)

### 2. Start your local LLM server

Run Llama 3 (or another instruct model) in a tool like **LM Studio** and expose an HTTP endpoint matching the configuration in `src/llm/client.py` and `config/model.yaml`.

Update `config/model.yaml` if needed:

```
embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
llm_model: "llama-3-8b-local"
max_context_tokens: 3000
temperature: 0.1
top_k: 4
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
   - The app parses it page‑wise, chunks text with metadata, and indexes all chunks into the vector store.
2. **Ask a question**  
   - Enter a question such as “What is the main contribution of this paper?” or “How do they evaluate their method?”.  
   - Click **Generate Insight** to run retrieval + generation.

3. **Inspect answer and sources**  
   - The **Analysis** section shows the synthesized answer from the LLM.
   - Open **View Source Citations** to see every supporting passage with `[Source: file.pdf, Page: n]` and a snippet, allowing manual verification. 
   - At the bottom, check metrics: `Latency` and `Evidence Count`.

4. **Maintenance**  
   - Use the sidebar button **Clear Vector Database** to wipe the vector index if you want to start fresh with different documents.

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

That's it — this builds the image and starts the API on `http://localhost:8000`,
plus a Qdrant server on `http://localhost:6333` (dashboard at `/dashboard`).
Uploaded PDFs persist to `./data` on the host and the vector index lives in the
`qdrant_storage` Docker volume, so both survive container restarts.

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
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `TOP_K` | `4` | Number of chunks retrieved per question |

---

## Evaluation

`src/evaluation/run_eval.py` sweeps chunk size against a small hand-labeled test
set (`data/testset.json`, 20 questions across 5 papers in `data/raw_papers`),
re-indexing the documents at each chunk size and measuring retrieval quality
with precision/recall/MRR@k (`src/evaluation/retrieval_metrics.py`).

```
python -m src.evaluation.run_eval --testset data/testset.json --k 5
```

The sweep compares chunk sizes × retriever setups (`dense`, `hybrid`,
`hybrid+rerank`); restrict it with e.g. `--retrievers dense hybrid`.

Retrieval-only results (dense/Chroma retriever, k=5; measured before hybrid retrieval was added):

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

Passing `--with-generation` additionally scores faithfulness and answer
relevancy via `RagasEvaluator` (`src/evaluation/generation_metric.py`), using
GPT-4o-mini as an LLM judge — this requires an `OPENAI_API_KEY` and incurs
API costs, so it wasn't run for the results above.

---

## Design Choices & Limitations

- **Local‑first**: The system is designed to work with a locally hosted LLM, which improves data privacy but shifts responsibility for hardware/latency to the user.
- **Dense retrieval by default**: Hybrid retrieval and reranking are implemented but opt-in (`RETRIEVAL_MODE`, `RERANKER_MODEL`) until the retrieval ablation shows they pay off on this document set. The reranker adds roughly 200–400 ms per query on CPU.
- **In-memory BM25 index**: rebuilt from the vector store on startup and on every upload; fine for a few thousand chunks, but it should move out of application memory to scale.  
- **Page‑level, not sentence‑level citations**: Metadata tracks pages and file names; within‑page highlighting is not yet implemented.  
- **Table detection is heuristic**: PyMuPDF's table finder works well on simple bordered tables but can miss or fragment complex multi-row-group tables, and occasionally misfires on figures/charts. Detections with fewer than 2 rows or columns are filtered out, but this is not a full layout-analysis solution — verify table-derived answers (tagged `Table` in citations) against the source.
- **Model quality**: Answer quality depends heavily on the local model; small models can hallucinate, especially on very technical content.

These constraints are documented deliberately to encourage **trustworthy use** and make the project easy to extend in future iterations.

---

## Future Work

- Run the dense vs. hybrid vs. hybrid+rerank ablation (`--retrievers`) and pick the default from the results.  
- Implement confidence scoring (e.g. based on similarity scores) and display it alongside answers.  
- Run the RAGAS faithfulness/answer-relevancy sweep (`--with-generation`) now that retrieval-only evaluation is in place, once an OpenAI-compatible judge budget is available.  
- Support multiple document collections (e.g. “papers”, “ESG reports”, “internal policies”) with simple filters in the UI.

