import shutil
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src.asr.transcriber import AudioDecodeError
from src.config import get_settings
from src.ingestion.pdf_loader import load_pdf_pages
from src.preprocessing.chunker import RecursiveChunker
from src.rag_pipeline.pipeline import RAGPipeline

settings = get_settings()
RAW_DIR = settings.raw_dir
PERSIST_DIR = settings.persist_dir
RAW_DIR.mkdir(parents=True, exist_ok=True)
PERSIST_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Paper Technical Document Assistant API")

_chunker = RecursiveChunker(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
_pipeline: Optional[RAGPipeline] = None
_transcriber = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline(settings.rag_config(persist_dir=PERSIST_DIR))
    return _pipeline


def get_transcriber():
    """Whisper is loaded on the first spoken question, so text-only use never pays for it."""
    global _transcriber
    if _transcriber is None:
        _transcriber = settings.transcriber()
    return _transcriber


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    status: str
    citations: List[dict]
    source_docs: List[str]
    latency_ms: int
    retrieval_count: int


class AskAudioResponse(AskResponse):
    transcript: str  # what Whisper heard, so the client can show (and check) it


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

    pages = load_pdf_pages(dest, **settings.clean_options)
    all_chunks = []
    for page_data in pages:
        all_chunks.extend(_chunker.chunk_page(page_data))

    get_pipeline().index_chunks(all_chunks)
    return UploadResponse(filename=file.filename, chunks_indexed=len(all_chunks))


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty.")

    return AskResponse(**_answer(payload.question))


@app.post("/ask-audio", response_model=AskAudioResponse)
def ask_audio(file: UploadFile = File(...)):
    """Ask by voice: a WAV recording is transcribed with Whisper, then answered like /ask."""
    # Sync on purpose: FastAPI runs it in a worker thread, so transcription doesn't
    # block the event loop for other requests.
    audio = file.file.read()
    try:
        transcript = get_transcriber().transcribe(audio)
    except AudioDecodeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if not transcript:
        raise HTTPException(status_code=422, detail="No speech recognized in the recording.")
    return AskAudioResponse(transcript=transcript, **_answer(transcript))


def _answer(question: str) -> dict:
    result = get_pipeline().answer(question)
    if result.get("status") in ("error", "model_error"):
        # The LLM is unreachable or stuck (e.g. LM Studio needs the model reloaded): a 503
        # with the client's explanation, rather than a 200 whose "answer" is an error text.
        raise HTTPException(status_code=503, detail={"status": result["status"], "message": result.get("answer", "")})
    return {
        "answer": result.get("answer", ""),
        "status": result.get("status", "unknown"),
        "citations": result.get("citations", []),
        "source_docs": result.get("source_docs", []),
        "latency_ms": result.get("latency_ms", 0),
        "retrieval_count": result.get("retrieval_count", 0),
    }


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
