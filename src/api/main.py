import os
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.ingestion.pdf_loader import load_pdf_pages
from src.preprocessing.chunker import RecursiveChunker
from src.rag_pipeline.pipeline import RAGConfig, RAGPipeline

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
RAW_DIR = DATA_DIR / "raw_papers"
PERSIST_DIR = DATA_DIR / "vector_store"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PERSIST_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

app = FastAPI(title="Paper Technical Document Assistant API")

_chunker = RecursiveChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
_pipeline: Optional[RAGPipeline] = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        cfg = RAGConfig(
            embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            llm_model=os.getenv("LLM_MODEL", "llama-3-8b-local"),
            persist_dir=str(PERSIST_DIR),
            top_k=int(os.getenv("TOP_K", "4")),
            vector_store=os.getenv("VECTOR_STORE", "qdrant"),
            qdrant_url=os.getenv("QDRANT_URL") or None,
            retrieval_mode=os.getenv("RETRIEVAL_MODE", "dense"),
            reranker_model=os.getenv("RERANKER_MODEL") or None,
        )
        _pipeline = RAGPipeline(cfg)
    return _pipeline


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    status: str
    citations: List[dict]
    source_docs: List[str]
    latency_ms: int
    retrieval_count: int


class UploadResponse(BaseModel):
    filename: str
    chunks_indexed: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    dest = RAW_DIR / file.filename
    dest.write_bytes(await file.read())

    pages = load_pdf_pages(dest)
    all_chunks = []
    for page_data in pages:
        all_chunks.extend(_chunker.chunk_page(page_data))

    get_pipeline().index_chunks(all_chunks)
    return UploadResponse(filename=file.filename, chunks_indexed=len(all_chunks))


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty.")

    result = get_pipeline().answer(payload.question)
    return AskResponse(
        answer=result.get("answer", ""),
        status=result.get("status", "unknown"),
        citations=result.get("citations", []),
        source_docs=result.get("source_docs", []),
        latency_ms=result.get("latency_ms", 0),
        retrieval_count=result.get("retrieval_count", 0),
    )


@app.delete("/clear")
def clear_vector_store():
    global _pipeline
    if _pipeline is not None:
        retriever = _pipeline.retriever
        if getattr(retriever, "is_remote", False):
            retriever.clear()  # a Qdrant server keeps its data outside PERSIST_DIR
        # Release the client before deleting its files: embedded Qdrant holds file
        # locks, and Windows refuses to delete locked files.
        retriever.close()
    if PERSIST_DIR.exists():
        shutil.rmtree(PERSIST_DIR)
    PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    _pipeline = None  # force re-init (and a fresh vector store client) on next request
    return {"status": "cleared"}
