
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

`data/testset_euroncap.json` holds **47 questions**, each labelled with the
document and page(s) that contain the answer. Each question carries a tag for
its type: plain lookups (26), paraphrased questions (9), table lookups (6), and
acronym or code questions such as `CPNCO-50`, `EPTa` or `TB012` (6). Every page
label was checked programmatically against the PDF text.

### Method

`src/evaluation/run_eval.py` re-indexes the documents for each chunk size × retriever
setup and measures whether the labelled page shows up in the top-k results
(precision/recall/MRR@k, `src/evaluation/retrieval_metrics.py`):

```
python -m src.evaluation.run_eval --testset data/testset_euroncap.json --k 5
```

Next to the summary CSV (`--out`), each run writes `*_per_question.csv` (every
question's scores, so misses can be inspected) and `*_by_tag.csv` (metrics per
question type). Restrict the sweep with e.g. `--retrievers dense hybrid`. The three
setups are:

- `dense`: Qdrant cosine search on MiniLM embeddings
- `hybrid`: dense top-20 + BM25 top-20, fused with RRF
- `hybrid+rerank`: hybrid, with the fused pool re-scored by the MiniLM cross-encoder

### Results (k = 5)

Measured before boilerplate removal was added; see [Boilerplate removal](#boilerplate-removal)
for the re-run with cleaned PDFs.

| chunk_size | retriever | precision@5 | recall@5 | mrr@5 |
|---|---|---|---|---|
| 256  | dense         | 0.174 | 0.819 | 0.683 |
| 256  | hybrid        | 0.174 | 0.830 | 0.729 |
| 256  | hybrid+rerank | 0.200 | 0.936 | 0.798 |
| 512  | dense         | 0.183 | 0.862 | 0.683 |
| 512  | hybrid        | 0.191 | 0.915 | 0.771 |
| 512  | hybrid+rerank | 0.196 | 0.926 | 0.809 |
| 1024 | dense         | 0.157 | 0.745 | 0.650 |
| 1024 | hybrid        | 0.191 | 0.904 | 0.707 |
| **1024** | **hybrid+rerank** | **0.200** | **0.947** | **0.824** |

**Findings**

- **Hybrid + reranking wins at every chunk size.** Compared with dense search,
  recall@5 rises by 0.06–0.20 and MRR@5 by 0.12–0.17. Dense search misses the
  correct page for about 1 question in 6; the full pipeline misses it for about
  1 in 20. This is why hybrid + reranking is the default.
- **BM25 matters most with large chunks.** At chunk size 1024, adding BM25 alone
  lifts recall from 0.745 to 0.904. A large chunk mixes several topics, which
  dilutes its embedding, but an exact term like a scenario code still matches.
- **The reranker mainly improves ordering.** It moves the right page closer to
  rank 1 (MRR +0.04–0.12 over hybrid) and recovers the remaining misses at 256.
- **Precision@5 is capped near 0.2**, because most questions have a single
  correct page among five results. It is not a useful signal here.

### By question type

Recall@5 / MRR@5 at chunk size 1024 (all sizes are in `*_by_tag.csv`):

| question type (n) | dense | hybrid | hybrid+rerank |
|---|---|---|---|
| lookup (26)     | 0.750 / 0.667 | 0.885 / 0.718 | **0.962 / 0.788** |
| paraphrase (9)  | 0.778 / 0.611 | 1.000 / 0.781 | **1.000 / 1.000** |
| table (6)       | 0.500 / 0.500 | 0.833 / 0.575 | **0.833 / 0.750** |
| acronym (6)     | 0.917 / 0.783 | 0.917 / 0.681 | **0.917 / 0.792** |

- **The gain is not limited to questions that reuse the documents' wording.**
  On paraphrased questions, hybrid + reranking reaches recall 1.0 and MRR
  0.94–1.0 at every chunk size, against MRR 0.61–0.82 for dense. With small
  chunks, dense search already finds these pages, so the gain there is ranking.
- **Lookup questions carry most of the overall gain.** Recall rises from
  0.75–0.83 (dense) to 0.962 at every chunk size, across 26 questions.
- **Acronym and code questions don't benefit from the reranker.** At chunk size
  512, their recall drops from 0.917 (hybrid) to 0.750 (hybrid+rerank). Per
  question, the MS MARCO cross-encoder pushes down the chunks that define
  scenario codes like `CPNCO-50` and `CCFhol`. It was trained on web search and
  doesn't know this vocabulary. With 6 questions this is a pattern, not a
  proven effect, but it is where a reranker fine-tuned on this domain would pay off.
- **One table question is missed by every setup** (the Lane Support Systems score
  split). This points to a table-extraction problem on that page rather than to
  retrieval.

**Caveats**

- 47 questions is small: one question is worth about 0.02 overall recall, and
  0.11–0.17 within a question type. The gap between dense and hybrid+rerank
  (5–9 questions) is solid, but differences of about 0.01, such as hybrid vs
  hybrid+rerank at 512, are noise.
- The questions were written from the PDF text, not collected from real users.
  The paraphrase subset suggests the gain holds without exact wording, but it
  has only 9 questions.
- The results come from a single run on CPU. The pipeline is deterministic: a
  repeat run reproduced every number. The reranker adds about 200–400 ms per
  query, which is small next to local LLM generation.

The original benchmark on five RAG research papers (`data/testset.json`, 20
questions, dense only) is kept for reference. It is superseded by the Euro NCAP
benchmark, which has more questions and checked labels.

### Boilerplate removal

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
  The testset should accept every page that answers a question (#6).

### Spoken questions

To check voice input end to end, all 47 questions were read aloud by a synthetic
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
- **One chunk size everywhere**: the app and API chunk at 1024 characters with 256 overlap, the best setting in the benchmark. With hybrid + reranking, 512 scores within noise of it, while 1024 does better on acronym questions. The eval still sweeps 256/512/1024 with the same overlap ratio (chunk size / 4).
- **In-memory BM25 index**: rebuilt from the vector store on startup and on every upload; fine for a few thousand chunks, but it should move out of application memory to scale.  
- **Page‑level, not sentence‑level citations**: Metadata tracks pages and file names; within‑page highlighting is not yet implemented.  
- **Table detection is heuristic**: PyMuPDF's table finder works well on simple bordered tables but can miss or fragment complex multi-row-group tables, and occasionally misfires on figures/charts. Detections with fewer than 2 rows or columns are filtered out, but this is not a full layout-analysis solution — verify table-derived answers (tagged `Table` in citations) against the source.
- **Model quality**: Answer quality depends heavily on the local model; small models can hallucinate, especially on very technical content.

These constraints are documented deliberately to encourage **trustworthy use** and make the project easy to extend in future iterations.

---

## Future Work

- Fine-tune the cross-encoder (or try a domain-adapted one) on Euro NCAP terminology, so it stops demoting chunks that define scenario codes.
- Bias Whisper toward the indexed documents' vocabulary (e.g. a decoding prompt built from acronyms in the corpus) so scenario codes like `CCFhol` are transcribed correctly, and re-test with real recorded speakers.
- Investigate the Lane Support Systems table that no retriever finds, and grow the testset with questions written by real users.
- Implement confidence scoring (e.g. based on similarity scores) and display it alongside answers.  
- Run the RAGAS faithfulness/answer-relevancy sweep (`--with-generation`) now that retrieval-only evaluation is in place, once an OpenAI-compatible judge budget is available.  
- Support multiple document collections (e.g. “papers”, “ESG reports”, “internal policies”) with simple filters in the UI.

