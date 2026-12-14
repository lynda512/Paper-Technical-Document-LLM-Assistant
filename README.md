
# AI Engineering Assistant for Technical PDFs

This project is a **RAG-based assistant** for technical documents: regulations, test protocols, specs and papers.  
Users upload a PDF. The system indexes it with page‑level metadata, retrieves passages with **hybrid search (dense + BM25) on Qdrant plus cross‑encoder reranking**, and a local LLM generates answers **with explicit source citations**.

The goal is to move from a quick RAG demo to a **hardened, observable assistant** that surfaces verifiable insights instead of opaque answers.

**Who it's for:** engineers who need grounded, citation-backed answers out of dense PDFs
without manually hunting through pages. The reference use case is **automotive safety
regulation**: the retrieval pipeline is evaluated on seven Euro NCAP assessment and test
protocols (see [Evaluation](#evaluation)). Questions like "Which impact speed range gives a
yellow result in a CCRs test?" or "In 2023-2024, what minimum Pedestrian (VRU) box score is
needed for a 5-star rating?" hinge on specific thresholds, table values and scenario codes
spread over hundreds of near-identical pages. On those, embedding search alone misses the
right page for about 1 question in 6. Everything runs locally,
so documents never leave your machine.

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
  - Uses a `RecursiveChunker` to create overlapping text chunks suitable for semantic search. Chunk ids are deterministic, so re-indexing a document overwrites its chunks instead of duplicating them.

-  **Boilerplate removal**  
  - Running headers and footers (e.g. `Version 4.3.1` / `February 2024`) and printed page numbers are stripped before chunking. A line counts as boilerplate when it recurs at the top or bottom of at least 40% of a document's pages.
  - Leading front matter (cover, copyright notice, table of contents) is skipped. A table of contents otherwise matches many questions without answering any.
  - Both steps can be switched off (`STRIP_BOILERPLATE`, `SKIP_FRONT_MATTER`).

-  **Table-aware parsing**  
  - Detects tables on each page (`pdf_loader._extract_tables`, via PyMuPDF's table finder) and converts them to markdown, preserving row/column structure that plain text extraction would flatten.
  - `RecursiveChunker.chunk_page()` keeps each detected table as its own whole chunk instead of splitting it mid-row, so results tables, spec sheets, and comparison tables stay queryable.

-  **Semantic retrieval over Qdrant**  
  - Embeddings via `sentence-transformers/all-MiniLM-L6-v2`.
  - Qdrant vector store (cosine) with idempotent upserts and metadata filtering. Runs embedded (persisted to `data/vector_store`, no server needed) or against a Qdrant server via `QDRANT_URL`.
  - ChromaDB remains available as an alternative backend (`VECTOR_STORE=chroma`); both implement the same retriever interface.

-  **Hybrid retrieval with reranking (default)**  
  - Dense search and BM25 keyword search run side by side and are merged with Reciprocal Rank Fusion. This way, exact terms that embeddings blur (acronyms like `AEB C2C` or `LSS`, test codes, thresholds like `TTC 4 s`) are still found.
  - A Hugging Face cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, PyTorch) re-scores the fused top-20 candidates before the top-k go to the LLM.
  - On the Euro NCAP benchmark this lifts recall@5 from 0.75–0.86 (dense only) to 0.93–0.95. Both stages can be switched off (`RETRIEVAL_MODE=dense`, `RERANKER_MODEL=none`).

-  **Voice questions (speech-to-text)**  
  - Questions can be spoken instead of typed: a microphone input in the Streamlit UI, or `POST /ask-audio` with a WAV file.
  - Transcribed locally with OpenAI's Whisper (`openai/whisper-base` by default) through the Hugging Face `transformers` ASR pipeline. Audio never leaves the machine.
  - In the UI, the transcript fills the question box rather than going straight to the LLM, so a misheard scenario code can be corrected first.
  - WAV is decoded with the standard library and resampled with scipy, so no ffmpeg install is needed.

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
    C --> B2["BM25 keyword index<br/>rebuilt from the vector store"]
    Q[Question] --> E
    Q --> B2
    E --> F["Reciprocal Rank Fusion<br/>dense top-20 + BM25 top-20"]
    B2 --> F
    F --> R["Cross-encoder reranker<br/>MiniLM → top-k, metadata preserved"]
    R --> G["Prompt construction<br/>SYSTEM_PROMPT + formatted context"]
    G --> H["Local LLM<br/>LLMClient → LM Studio / OpenAI-compatible server"]
    H --> I["Streamlit UI or FastAPI<br/>answer + citations"]
```

### Key modules

- `src/ingestion/pdf_loader.py`  
  - `load_pdf_pages(path)`: returns a list of `{text, tables, page, source}` dicts for downstream chunking — `tables` is a list of markdown-formatted tables detected on that page. Boilerplate is removed by default.

- `src/ingestion/cleaning.py`  
  - `clean_document(pages)`: drops leading front matter and strips repeated header/footer lines and page numbers from one document's pages.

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

- `src/config.py`  
  - `Settings` (`pydantic-settings`): every app/API setting in one typed class, read from environment variables or `.env` and validated at startup. A typo like `RETRIEVAL_MODE=hybird` or a chunk overlap larger than the chunk size fails immediately with a clear error. `settings.rag_config()` builds the pipeline config from it.

- `src/asr/transcriber.py`  
  - `load_wav(data)`: decodes PCM WAV (any rate, mono or stereo) into Whisper's 16 kHz mono float input.
  - `WhisperTranscriber.transcribe(audio)`: speech-to-text with a Whisper checkpoint, with the spoken language pinned (default English).

- `src/llm/client.py`  
  - `LLMClient`: HTTP client for a local LLM endpoint (e.g. LM Studio), returning structured responses used by the pipeline.

- `src/rag_pipeline/pipeline.py`  
  - `RAGConfig`: configuration for embedding model, LLM model id, vector store backend (`qdrant`/`chroma`), store path or Qdrant URL, retrieval mode (`dense`/`hybrid`), optional reranker model, `top_k`, and temperature.
  - `make_retriever(cfg)`: builds the configured vector store, wrapped in `HybridRetriever` for hybrid mode.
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

Run Llama 3 (or another instruct model) in a tool like **LM Studio** with its
OpenAI-compatible server enabled (by default `http://127.0.0.1:1234/v1`).
If answers stop with "the model fails every request", see
[Troubleshooting](#troubleshooting-lm-studio-model-stuck-after-an-error).

All settings have working defaults. To change any of them, copy `.env.example` to
`.env` and edit it, or set the variables in your shell. See
[Configuration](#configuration) for the full list.

```
cp .env.example .env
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
   - Type a question such as “Which impact speed range gives a yellow result in a CCRs test?”, or record it with **Ask by voice**. The transcript appears in the question box, where you can correct it.  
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
curl -X POST http://localhost:8000/upload -F "file=@data/raw_papers/EuroNCAP_AEB_C2C_Test_Protocol_v4.3.1.pdf"

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which car-to-car scenarios does the AEB C2C protocol test?"}'

# Ask by voice (16-bit PCM WAV); the response adds the "transcript" field
curl -X POST http://localhost:8000/ask-audio -F "file=@question.wav"

# Clear the vector store
curl -X DELETE http://localhost:8000/clear
```

Interactive API docs are available at `http://localhost:8000/docs`.

If the LLM cannot answer, `/ask` and `/ask-audio` return **503** with
`{"detail": {"status": "error" | "model_error", "message": "..."}}` instead of an
answer. `model_error` means the server is up but the model needs reloading (see
[Troubleshooting](#troubleshooting-lm-studio-model-stuck-after-an-error)).

### Configuration

All settings live in one `Settings` class (`src/config.py`), shared by the
Streamlit app, the API and the evaluation. Set them as environment variables, in a
`.env` file (template: `.env.example`), or via `docker run -e`. Invalid values stop
the app at startup with a validation error.

| Variable | Default | Purpose |
|---|---|---|
| `CHUNK_SIZE` | `1024` | Characters per chunk (best setting in the [benchmark](#evaluation)) |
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
| `TOP_K` | `4` | Number of chunks retrieved per question |
| `VECTOR_STORE` | `qdrant` | `qdrant` or `chroma` |
| `QDRANT_URL` | `http://qdrant:6333` (compose) | Qdrant server; unset = embedded Qdrant in `data/vector_store` |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` (dense + BM25 + RRF) or `dense` |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder for hybrid mode; `none` disables reranking |
| `CANDIDATE_K` | `20` | Candidates each retriever contributes before fusion and reranking |
| `ASR_MODEL` | `openai/whisper-base` | Whisper checkpoint for spoken questions |
| `ASR_LANGUAGE` | `en` | Spoken language; `none` lets Whisper detect it |
| `ASR_MAX_SECONDS` | `60` | Longest accepted recording |

### Troubleshooting: LM Studio model stuck after an error

Llama 3 8B in LM Studio sometimes ends up in a broken state: a corrupted KV cache
(`inconsistent sequence positions` in the server log) or a lost GPU device
(`vk::Queue::submit: ErrorDeviceLost`). The server keeps running and lists the model as
loaded, but every chat request returns HTTP 400 until the model is reloaded.

- **Detection.** On a 400, the client sends a one-token "ping". If even that is rejected,
  the model is broken, not the request. The UI then shows an error box asking you to
  reload the model, and the API returns 503 with `"status": "model_error"`. A 400 that
  the ping passes, such as a prompt over the context length, is reported as an ordinary
  request error.
- **Fix by hand.** Unload and load the model in LM Studio, or run:

  ```
  lms unload meta-llama-3-8b-instruct
  lms load meta-llama-3-8b-instruct
  ```
- **Automatic recovery.** With `LLM_AUTO_RELOAD=true`, the client runs those two commands
  itself and retries the question once. In testing, recovery took about a minute.
  It needs LM Studio's `lms` CLI (on `PATH` or in `~/.lmstudio/bin`) and an
  `LLM_BASE_URL` on `localhost`. Inside Docker, the CLI isn't available, so reload by hand.
- **Long eval runs** (`--with-citations`, `--with-generation`) stop after 3 consecutive LLM
  failures, rather than failing every remaining question. The questions answered so far
  are still saved, and the run exits with an error that says the results are partial.
- **Integrated GPUs crash more often.** On a laptop with Intel Iris Xe graphics, the
  device-lost error hit after a few to a dozen answers with the full model on the GPU.
  A reload helped only until the next long prompt. Keep the default `LLM_TIMEOUT` (300 s)
  or raise it. Requests are never resent automatically: LM Studio keeps generating an
  answer the client gave up on, so a resent request runs alongside it and adds load. That
  overlap preceded the crashes when the timeout was 120 s. Loading the model with
  `--gpu off` avoids the GPU for generation, but on that laptop it made each answer take
  about 6 minutes instead of 1–3.

---

## Evaluation

### Benchmark: Euro NCAP protocols

The retrieval pipeline is benchmarked on seven Euro NCAP documents (≈230 pages):
the Overall Rating, Safety Assist, VRU, Child Occupant Protection and Far Side
assessment protocols, plus the AEB Car-to-Car and AEB LSS/VRU test protocols.
The PDFs are copyrighted and not committed, so a script fetches the exact versions
the labels were written against:

```
python scripts/download_euroncap.py          # → data/raw_papers/
```

`data/testset_euroncap.json` holds **83 questions** across all seven documents.
Each question records where its answer lives and how it is asked:

```json
{
  "id": "ncap-056",
  "question": "How is the lateral offset d calculated for the AEB motorcyclist oncoming and overtaking test paths?",
  "ground_truth": "d = d1 + d2 + half of the vehicle width (m).",
  "question_type": "lookup",
  "modality": "formula",
  "multi_section": false,
  "sources": [
    {"doc": "EuroNCAP_AEB_LSS_VRU_Test_Protocol_v4.5.1.pdf", "pages": [44],
     "section": "7.4.5 Car-to-Motorcyclist oncoming", "evidence": "d = d1 + d2 + Half of the vehicle width"},
    {"doc": "EuroNCAP_AEB_LSS_VRU_Test_Protocol_v4.5.1.pdf", "pages": [46],
     "section": "7.4.6 Car-to-Motorcyclist overtaking", "evidence": "d = d1 + d2 + Half of the vehicle width"}
  ]
}
```

| field | values (count) |
|---|---|
| `question_type` | lookup (55), paraphrase (18), acronym or code such as `CPNCO-50`, `EPTa` (10) |
| `modality` | text (53), table (15), formula (11), diagram (4) |
| `multi_section` | true for 8 questions, e.g. "How is the AEB Car-to-Car total score calculated, and what verdict does a total of 5 points receive?" |

- **Pages are 1-based PDF page numbers.** Several pages or sources on one question
  are alternatives, so finding any one of them counts as a hit. In the example
  above, the formula is printed in both scenario sections. Likewise, the `CCFhol`
  scenario is defined in both the Safety Assist and the AEB Car-to-Car protocols.
- **`multi_section` questions need several sections at once.** Each cited section
  is a required part of the answer. These questions are scored by the share of required
  pages retrieved.
- **Labels are checked, not trusted.** The `evidence` phrase must appear verbatim
  on every labelled page. `src/evaluation/testset.py` validates the schema with
  Pydantic. `scripts/check_testset.py` re-reads the PDFs and fails on any phrase
  missing from its page. It also lists other pages that contain the same phrase,
  so label gaps can be reviewed:

```
python scripts/check_testset.py   # 83 questions across 7 documents ... OK
```

### Method

`src/evaluation/run_eval.py` re-indexes the documents for each chunk size × retriever
setup and measures whether a labelled page shows up in the top-k results
(precision/recall/MRR@k, `src/evaluation/retrieval_metrics.py`). Recall@k is a hit rate
for single-section questions (any labelled page counts) and the share of required pages
for multi-section questions. NDCG@k also rewards rank: a single-section question scores 1.0
when a labelled page is ranked first, and a multi-section question when all of its
required pages fill the top ranks:

```
python -m src.evaluation.run_eval --testset data/testset_euroncap.json --k 5
```

Next to the summary CSV (`--out`), each run writes `*_per_question.csv` (every
question's scores, so misses can be inspected) and `*_breakdown.csv` (metrics per
question type, modality and single- vs multi-section). Restrict the sweep with e.g. `--retrievers dense hybrid`. The three
setups are:

- `dense`: Qdrant cosine search on MiniLM embeddings
- `hybrid`: dense top-20 + BM25 top-20, fused with RRF
- `hybrid+rerank`: hybrid, with the fused pool re-scored by the MiniLM cross-encoder

### Results (k = 5)

83 questions, PDFs cleaned of boilerplate (the default):

| chunk_size | retriever | precision@5 | recall@5 | mrr@5 | ndcg@5 |
|---|---|---|---|---|---|
| 256  | dense         | 0.183 | 0.795 | 0.680 | 0.701 |
| 256  | hybrid        | 0.195 | 0.861 | 0.727 | 0.748 |
| 256  | hybrid+rerank | 0.217 | **0.940** | 0.824 | 0.841 |
| 512  | dense         | 0.169 | 0.747 | 0.645 | 0.665 |
| 512  | hybrid        | 0.202 | 0.880 | 0.711 | 0.747 |
| 512  | hybrid+rerank | 0.207 | 0.916 | 0.828 | 0.839 |
| 1024 | dense         | 0.176 | 0.777 | 0.645 | 0.670 |
| 1024 | hybrid        | 0.202 | 0.892 | 0.742 | 0.762 |
| **1024** | **hybrid+rerank** | **0.210** | **0.916** | **0.843** | **0.848** |

**Findings**

- **Hybrid + reranking wins at every chunk size.** Compared with dense search,
  recall@5 rises by 0.14–0.17 and MRR@5 by 0.14–0.20. Dense search misses the
  correct page for about 1 question in 5; the full pipeline misses it for about
  1 in 12. This is why hybrid + reranking is the default.
- **BM25 and the reranker each contribute.** Adding BM25 to dense lifts recall by
  0.07–0.13. The reranker then mainly improves ordering: MRR rises by 0.10–0.12
  over hybrid, which puts the right page at rank 1 noticeably more often.
- **Chunk size matters little once the reranker is on.** 256 has the best recall
  (0.940) and 1024 has the best MRR (0.843). The recall gap is 2 questions, which
  is within noise (see caveats). 1024 stays the default: it ranks the answer
  highest, and the earlier 47-question run also favoured it.
- **NDCG@5 confirms the ranking.** It tracks MRR closely, since most questions need one
  page. Where it adds information is on multi-section questions: hybrid + reranking reaches
  0.54–0.65 there, against 0.32–0.39 for dense search, but still far below its 0.86–0.88
  on single-section questions.
- **Precision@5 is capped near 0.2**, because most questions have a single
  correct page among five results. It is not a useful signal here.

An earlier 47-question version of this testset, run before boilerplate removal, gave
the same ranking of setups (hybrid+rerank at 1024: recall@5 0.947, MRR@5 0.824).

### Breakdowns

Recall@5 / MRR@5 at chunk size 1024 (all sizes are in `*_breakdown.csv`):

| group (n) | dense | hybrid | hybrid+rerank |
|---|---|---|---|
| *question type* | | | |
| lookup (55)     | 0.745 / 0.602 | 0.873 / 0.701 | **0.909 / 0.830** |
| paraphrase (18) | 0.806 / 0.682 | 0.944 / 0.814 | **0.944 / 0.889** |
| acronym (10)    | 0.900 / 0.808 | 0.900 / 0.833 | **0.900 / 0.833** |
| *modality* | | | |
| text (53)       | 0.783 / 0.663 | 0.925 / 0.774 | **0.943 / 0.854** |
| table (15)      | 0.767 / 0.532 | 0.833 / 0.647 | **0.900 / 0.900** |
| formula (11)    | 0.682 / 0.582 | 0.773 / 0.621 | **0.773 / 0.705** |
| diagram (4)     | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 0.875 |
| *scope* | | | |
| single-section (75) | 0.813 / 0.665 | 0.933 / 0.741 | **0.947 / 0.850** |
| multi-section (8)   | 0.438 / 0.450 | 0.500 / 0.750 | **0.625 / 0.781** |

- **Paraphrased questions are not harder.** Hybrid + reranking reaches recall
  0.94–1.0 on them at every chunk size. The gain does not depend on reusing the
  documents' wording.
- **Tables gain most from reranking.** MRR on table questions rises from 0.53
  (dense) to 0.90. Flattened table text embeds poorly, but the cross-encoder
  reads it well enough to rank it first.
- **Formulas are the weakest modality, and they depend on chunk size.** At 256,
  hybrid + reranking finds every formula page (recall 1.0). At 1024 it finds
  0.77. A formula is a short line among symbol definitions, so a large chunk
  dilutes it. Two formula questions (the COP installation score and the VRU
  correction factor) are found at 256 but missed at 1024.
- **Multi-section questions are the clear gap.** Hybrid + reranking retrieves every
  required section for only 2–4 of the 8 questions. For the rest it finds one of
  two sections, for recall 0.63–0.75. Top-k retrieval of a single question cannot cover two distant
  sections. This calls for query decomposition: one retrieval per sub-question.
- **Acronym and code questions don't benefit from the reranker.** At chunk size
  512, their recall drops from 0.900 (hybrid) to 0.800 (hybrid+rerank). The
  MS MARCO cross-encoder was trained on web search, and it pushes down chunks that
  define scenario codes like `CPNCO-50`. A reranker fine-tuned on this domain
  would help here.
- **Diagram questions are too few (4) to compare.** All four are found by every
  setup.
- **Missed by every setup at every chunk size:** the Lane Support Systems score split (a table, which points to table extraction on that page) and the
  acceleration filter in the AEB Car-to-Car protocol.

**Caveats**

- One question is worth about 0.012 overall recall, but 0.09–0.25 within a small
  group (acronym, formula, diagram, multi-section). The gap between dense and
  hybrid+rerank (11–14 questions) is solid. Differences of a few hundredths
  between chunk sizes, or within small groups, are noise.
- The questions were written from the PDF text, not collected from real users.
- The results come from a single run on CPU. The pipeline is deterministic: a
  repeat run reproduced every number. The reranker adds about 200–400 ms per
  query, which is small next to local LLM generation.

The original benchmark on five RAG research papers (`data/testset.json`, 20
questions, dense only) is kept for reference. It is superseded by the Euro NCAP
benchmark, which has more questions and checked labels.

### Boilerplate removal

*Measured on the earlier 47-question version of the testset.*

The sweep was re-run with headers, footers, page numbers and front matter removed
(the default since then). On the seven protocols, cleaning skips 3–5 front-matter pages per
document and strips the version/date header and page number from every body page. None of
the 47 labelled answer pages are affected.

**Boilerplate no longer reaches the LLM.** Share of top-5 results that come from a
cover, copyright or table-of-contents page (chunk size 1024):

| retriever | before cleaning | after cleaning |
|---|---|---|
| dense | 14 / 235 results (11 of 47 questions) | **0** |
| hybrid+rerank | 3 / 235 results (3 of 47 questions) | **0** |

**The default setup's scores are unchanged:** hybrid+rerank at chunk size 1024 stays at
recall@5 0.947 / MRR@5 0.824. Recall@5 for every setting, before → after cleaning:

| chunk_size | dense | hybrid | hybrid+rerank |
|---|---|---|---|
| 256  | 0.819 → 0.819 | 0.830 → 0.830 | 0.936 → 0.926 |
| 512  | 0.862 → **0.713** | 0.915 → 0.862 | 0.926 → 0.926 |
| 1024 | 0.745 → 0.766 | 0.904 → 0.926 | 0.947 → 0.947 |

**Dense-only retrieval is fragile, and the full pipeline is not.** Cleaning removes no
answer text, but it shifts every chunk boundary by a line or two. That alone moved
dense recall at chunk size 512 by 0.15 (7 questions). In those cases the correct chunk
and a near-duplicate were within about 0.03 cosine distance, so small boundary shifts
reorder them. Hybrid + reranking moved by at most 0.01 at any size. Two takeaways:

- Single-setting differences for dense retrieval in the tables above are within this
  chunking noise. Only the dense vs hybrid+rerank gap is robust.
- Some "misses" are label gaps. "What is the CCFhol scenario?" is labelled with the
  Safety Assist protocol only, but the AEB Car-to-Car protocol defines the scenario too.
  The testset now labels every page that answers a question, and `scripts/check_testset.py`
  flags pages that repeat a question's evidence.

### Spoken questions

To check voice input end to end, all 47 questions of the earlier testset version were read aloud by a synthetic
voice (Windows SAPI, en-US) and transcribed with Whisper. The transcripts were then
sent through the default retriever (hybrid + rerank, chunk size 1024):

| questions | word error rate | CPU time per question | recall@5 | MRR@5 |
|---|---|---|---|---|
| typed | – | – | 0.947 | 0.824 |
| spoken → `whisper-base` | 0.101 | 4.3 s | 0.936 | 0.798 |
| spoken → `whisper-small` | 0.117 | 12.8 s | 0.936 | 0.823 |

- **Transcription errors barely affect retrieval.** Recall drops by 0.011,
  about half a question. Whisper mangles domain terms: "Euro NCAP" becomes
  "Euro and CAP", "CCFhol" becomes "CC file", "HIC" becomes "HEEK". The rest of
  the question usually carries enough meaning for hybrid search to still find
  the page. The remaining misses come from test names garbled beyond
  recognition ("AEB/LSS VRU" heard as "AEB slash LS SVR U") and the Lane
  Support Systems question that typed input misses too.
- **`whisper-base` is the default.** It matches `whisper-small` on recall at a
  third of the CPU time. `small` ranks the right page slightly higher (MRR 0.823
  vs 0.798), so it is worth switching to (`ASR_MODEL=openai/whisper-small`) on a GPU.
- Part of the word error rate is formatting, not mistakes: "2020 to 2024" for
  "2020-2024", "kilometers per hour" for "km/h".
- **Caveat:** a clean synthetic voice is easier than real speakers, accents and
  background noise, so treat these numbers as an upper bound.

### Generation quality

Passing `--with-generation` additionally scores faithfulness and answer
relevancy via `RagasEvaluator` (`src/evaluation/generation_metric.py`), using
GPT-4o-mini as an LLM judge. This needs an `OPENAI_API_KEY` and incurs API
costs, so it wasn't run for the results above.

---

## Design Choices & Limitations

- **Local‑first**: The system is designed to work with a locally hosted LLM, which improves data privacy but shifts responsibility for hardware/latency to the user.
- **Hybrid + reranking by default**: chosen from the measured ablation, not by assumption (see [Evaluation](#evaluation)). The cost is roughly 200–400 ms per query for the reranker on CPU, plus loading a second model at startup. `RERANKER_MODEL=none` or `RETRIEVAL_MODE=dense` trade accuracy for speed.
- **One chunk size everywhere**: the app and API chunk at 1024 characters with 256 overlap, the setting with the best MRR in the benchmark. With hybrid + reranking, 256 and 512 score within noise of it on recall. 256 is better on formulas, which a small chunk doesn't dilute. The eval still sweeps 256/512/1024 with the same overlap ratio (chunk size / 4).
- **In-memory BM25 index**: rebuilt from the vector store on startup and on every upload; fine for a few thousand chunks, but it should move out of application memory to scale.  
- **Page‑level, not sentence‑level citations**: Metadata tracks pages and file names; within‑page highlighting is not yet implemented.  
- **Table detection is heuristic**: PyMuPDF's table finder works well on simple bordered tables but can miss or fragment complex multi-row-group tables, and occasionally misfires on figures/charts. Detections with fewer than 2 rows or columns are filtered out, but this is not a full layout-analysis solution — verify table-derived answers (tagged `Table` in citations) against the source.
- **Model quality**: Answer quality depends heavily on the local model; small models can hallucinate, especially on very technical content.

These constraints are documented deliberately to encourage **trustworthy use** and make the project easy to extend in future iterations.

---

## Future Work

- Fine-tune the cross-encoder (or try a domain-adapted one) on Euro NCAP terminology, so it stops demoting chunks that define scenario codes.
- Bias Whisper toward the indexed documents' vocabulary (e.g. a decoding prompt built from acronyms in the corpus) so scenario codes like `CCFhol` are transcribed correctly, and re-test with real recorded speakers.
- Decompose multi-section questions into sub-queries (one retrieval each) and merge the results; today only 2–4 of 8 such questions get every required section into the top 5.
- Investigate the Lane Support Systems table and the AEB acceleration-filter page that no retriever finds, and grow the testset with questions written by real users.
- Implement confidence scoring (e.g. based on similarity scores) and display it alongside answers.  
- Run the RAGAS faithfulness/answer-relevancy sweep (`--with-generation`) now that retrieval-only evaluation is in place, once an OpenAI-compatible judge budget is available.  
- Support multiple document collections (e.g. “papers”, “ESG reports”, “internal policies”) with simple filters in the UI.

