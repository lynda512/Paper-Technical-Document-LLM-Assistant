# Architecture

[← Back to README](../README.md)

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

## Ingestion

- **PDF parsing with page metadata.** PDFs are parsed page by page. Each chunk keeps
  `source` (file name) and `page`.
- **Boilerplate removal.** Running headers and footers (e.g. `Version 4.3.1` /
  `February 2024`) and printed page numbers are stripped before chunking. A line counts
  as boilerplate when it recurs at the top or bottom of at least 40% of a document's
  pages. Leading front matter (cover, copyright notice, table of contents) is skipped,
  because a table of contents matches many questions without answering any. Both steps
  can be switched off (`STRIP_BOILERPLATE`, `SKIP_FRONT_MATTER`).
- **Table-aware parsing.** Tables are detected on each page with PyMuPDF's table finder
  and converted to markdown, which preserves the row/column structure that plain text
  extraction flattens. Tables are chunked apart from the text and tagged
  `content_type="table"`. A table up to 320 characters stays whole; a longer one is
  split into groups of whole rows, each repeating the header row, so every piece fits
  the embedder's 256-token input and still says what its columns mean. Empty rows are
  dropped.
- **Symbol-font decoding.** The protocols set signs such as `≥`, `≤`, `°` and check marks
  in the Symbol and Wingdings fonts, which PyMuPDF extracts as private-use codes
  (`0 points \uf0b3 2.62kN`). They are decoded by the font of the span they appear in
  (`0 points ≥ 2.62kN`), in both the page text and its tables.
- **Plain math letters.** Formulas typeset in Unicode math letters
  (`𝐶𝑜𝑟𝑟𝑒𝑐𝑡𝑖𝑜𝑛 𝐹𝑎𝑐𝑡𝑜𝑟`) are mapped to plain ones (`Correction Factor`), which the embedder
  would otherwise read as unknown tokens and BM25 couldn't match. Superscripts, fractions
  and other symbols are left as they are.
- **Recursive chunking.** Text is split at the coarsest boundary that keeps a chunk
  within `CHUNK_SIZE` characters: paragraphs, then lines, sentences and words. Single
  characters are used only for a "word" longer than a chunk. Neighbouring chunks
  overlap by up to `CHUNK_OVERLAP` characters of whole words or sentences.
- **Deterministic chunk ids.** Re-indexing a document overwrites its chunks instead of
  duplicating them.

## Retrieval

- **Dense search:** `sentence-transformers/all-MiniLM-L6-v2` embeddings in Qdrant
  (cosine). Qdrant runs embedded (persisted to `data/vector_store`, no server needed) or
  as a server via `QDRANT_URL`. ChromaDB is available as an alternative backend
  (`VECTOR_STORE=chroma`) with the same interface.
- **Hybrid search (default):** dense and BM25 keyword search run side by side and are
  merged with Reciprocal Rank Fusion. Exact terms that embeddings blur, such as
  acronyms (`AEB C2C`, `LSS`), test codes and thresholds (`TTC 4 s`), are still found.
- **Reranking:** a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) re-scores the
  fused top-20 candidates before the top-k go to the LLM.
- **Query decomposition (optional, off by default):** with `QUERY_DECOMPOSITION=true`, the
  LLM splits a multi-part question into sub-questions, each is retrieved separately, and
  the result lists are interleaved. It costs one extra LLM call and didn't improve the
  benchmark (see [Evaluation](evaluation.md#query-decomposition)).

## Generation and citations

- `LLMClient` talks to a local OpenAI-compatible server (e.g. Llama 3 8B in LM Studio).
- Every retrieved chunk is labelled `[Source: <file>, Page: <n>]`, or
  `[Table: <file>, Page: <n>]` for table chunks, and the model is asked to cite those
  labels. The UI lists every supporting passage under "View Source Citations".
- The system prompt also tells the model to answer from the protocol a question names,
  to read tables that arrive one cell per line as tables, and to check a value against
  each band's bounds before naming the colour, verdict or score it gets.
- The pipeline logs retrieval size, context length and end-to-end latency. The
  Streamlit footer shows latency and evidence count per query.

## Voice input

Questions can be spoken: a microphone input in the Streamlit UI, or `POST /ask-audio`
with a WAV file. Audio is transcribed locally with Whisper (`openai/whisper-base` by
default) through the `transformers` ASR pipeline. WAV is decoded with the standard
library and resampled with scipy, so no ffmpeg is needed. In the UI the transcript fills
the question box first, so a misheard scenario code can be corrected.

## Key modules

| Module | Contents |
|---|---|
| `src/ingestion/pdf_loader.py` | `load_pdf_pages(path)`: list of `{text, tables, page, source}` dicts; `tables` holds markdown tables found on the page. Boilerplate is removed by default. |
| `src/ingestion/cleaning.py` | `clean_document(pages)`: drops leading front matter, strips repeated header/footer lines and page numbers. |
| `src/preprocessing/chunker.py` | `RecursiveChunker.chunk_text()` splits pages at paragraph, line, sentence or word boundaries into overlapping chunks with metadata (`doc_id`, `page_number`, `file_name`). `chunk_page(page_data)` is the ingestion entry point and adds the page's tables, split by `split_table()` into row groups under a repeated header when longer than `table_max_chars`. |
| `src/embeddings/embedder.py` | Wraps `sentence-transformers` for documents and queries. |
| `src/retrieval/qdrant_retriever.py` | `QdrantRetriever` (default): idempotent `add_documents()`, metadata-filtered `query()`, `clear()`, `close()`. |
| `src/retrieval/retriever.py` | `ChromaRetriever`: the same interface on Chroma. |
| `src/retrieval/hybrid.py` | `HybridRetriever`: dense + BM25 → RRF → optional reranker, same interface. Its BM25 index is rebuilt from the vector store on startup. |
| `src/retrieval/bm25.py`, `fusion.py`, `reranker.py` | `BM25Retriever`, `reciprocal_rank_fusion()`, `CrossEncoderReranker`. |
| `src/retrieval/decompose.py` | `QueryDecomposer` (LLM splits a question into sub-questions) and `interleave_results()`. |
| `src/ingestion/math_letters.py` | `plain_math_letters(text)`: maps Unicode math letters and digits to plain ones. |
| `src/ingestion/symbol_fonts.py` | `decode_page_symbols(page, *texts)`: replaces Symbol/Wingdings private-use codes with the characters they stand for, by font. |
| `src/llm/prompts.py` | `SYSTEM_PROMPT` (answer only from context, cite sources, read tables and band limits) and `build_user_prompt(question, context)`. |
| `src/llm/client.py` | `LLMClient`: HTTP client for the local LLM, with broken-model detection (see [Troubleshooting](troubleshooting.md)). |
| `src/asr/transcriber.py` | `load_wav(data)` → 16 kHz mono float audio; `WhisperTranscriber.transcribe(audio)`. |
| `src/config.py` | `Settings` (`pydantic-settings`): all settings in one typed class, validated at startup. `settings.rag_config()` builds the pipeline config. |
| `src/rag_pipeline/pipeline.py` | `RAGConfig`, `make_retriever(cfg)`, `RAGPipeline.index_chunks(chunks)` and `RAGPipeline.answer(question)` (retrieve → format context → call LLM → answer, citations, latency, retrieval count). |
| `src/api/main.py` | FastAPI service (see [API & Docker](api.md)). |
| `src/ui/app.py` | Streamlit front end: upload, index, ask, inspect sources and metrics. |
| `src/evaluation/` | Retrieval and citation evaluation (see [Evaluation](evaluation.md)). |
