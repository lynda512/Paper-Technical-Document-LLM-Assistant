import io
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src.api import main as api_main


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(api_main, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(api_main, "PERSIST_DIR", tmp_path / "vector_store")
    api_main.RAW_DIR.mkdir(parents=True, exist_ok=True)
    api_main.PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    api_main._pipeline = None
    return TestClient(api_main.app)


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ask_rejects_empty_question(client):
    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 400


def test_ask_returns_pipeline_result(client, monkeypatch):
    fake_pipeline = MagicMock()
    fake_pipeline.answer.return_value = {
        "answer": "42",
        "status": "success",
        "citations": [{"source": "a.pdf", "page": 1}],
        "source_docs": ["some text"],
        "latency_ms": 10,
        "retrieval_count": 1,
    }
    monkeypatch.setattr(api_main, "get_pipeline", lambda: fake_pipeline)

    resp = client.post("/ask", json={"question": "What is the answer?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "42"
    assert body["retrieval_count"] == 1
    fake_pipeline.answer.assert_called_once_with("What is the answer?")


@pytest.mark.parametrize("status", ["error", "model_error"])
def test_ask_returns_503_when_the_llm_fails(client, monkeypatch, status):
    fake_pipeline = MagicMock()
    fake_pipeline.answer.return_value = {"answer": "❌ Reload the model", "status": status}
    monkeypatch.setattr(api_main, "get_pipeline", lambda: fake_pipeline)

    resp = client.post("/ask", json={"question": "What is the answer?"})

    assert resp.status_code == 503
    assert resp.json()["detail"] == {"status": status, "message": "❌ Reload the model"}


def _fake_answer_pipeline():
    fake = MagicMock()
    fake.answer.return_value = {
        "answer": "5 to 15 km/h", "status": "success", "citations": [], "source_docs": [],
        "latency_ms": 5, "retrieval_count": 0,
    }
    return fake


def test_ask_audio_transcribes_then_answers(client, monkeypatch):
    fake_pipeline = _fake_answer_pipeline()
    transcriber = MagicMock()
    transcriber.transcribe.return_value = "Which impact speed gives yellow in CCRs?"
    monkeypatch.setattr(api_main, "get_pipeline", lambda: fake_pipeline)
    monkeypatch.setattr(api_main, "get_transcriber", lambda: transcriber)

    resp = client.post("/ask-audio", files={"file": ("q.wav", io.BytesIO(b"RIFF..."), "audio/wav")})

    assert resp.status_code == 200
    body = resp.json()
    assert body["transcript"] == "Which impact speed gives yellow in CCRs?"
    assert body["answer"] == "5 to 15 km/h"
    transcriber.transcribe.assert_called_once_with(b"RIFF...")
    fake_pipeline.answer.assert_called_once_with("Which impact speed gives yellow in CCRs?")


def test_ask_audio_rejects_unreadable_audio(client, monkeypatch):
    from src.asr.transcriber import AudioDecodeError

    transcriber = MagicMock()
    transcriber.transcribe.side_effect = AudioDecodeError("Expected a PCM WAV file")
    monkeypatch.setattr(api_main, "get_transcriber", lambda: transcriber)

    resp = client.post("/ask-audio", files={"file": ("q.mp3", io.BytesIO(b"ID3"), "audio/mpeg")})
    assert resp.status_code == 400
    assert "WAV" in resp.json()["detail"]


def test_ask_audio_rejects_silence(client, monkeypatch):
    transcriber = MagicMock()
    transcriber.transcribe.return_value = ""
    monkeypatch.setattr(api_main, "get_transcriber", lambda: transcriber)

    resp = client.post("/ask-audio", files={"file": ("q.wav", io.BytesIO(b"RIFF"), "audio/wav")})
    assert resp.status_code == 422


def test_upload_rejects_non_pdf(client):
    resp = client.post(
        "/upload", files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")}
    )
    assert resp.status_code == 400


def test_upload_indexes_pdf_and_calls_pipeline(client, monkeypatch, make_pdf):
    fake_pipeline = MagicMock()
    monkeypatch.setattr(api_main, "get_pipeline", lambda: fake_pipeline)

    pdf_path = make_pdf("test.pdf", ["Hello world, this is a test paper."])
    with open(pdf_path, "rb") as f:
        resp = client.post(
            "/upload", files={"file": ("test.pdf", f, "application/pdf")}
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["filename"] == "test.pdf"
    assert body["chunks_indexed"] >= 1
    fake_pipeline.index_chunks.assert_called_once()


def test_clear_resets_vector_store(client):
    (api_main.PERSIST_DIR / "dummy.txt").write_text("x")

    resp = client.delete("/clear")

    assert resp.status_code == 200
    assert resp.json() == {"status": "cleared"}
    assert api_main.PERSIST_DIR.exists()
    assert not (api_main.PERSIST_DIR / "dummy.txt").exists()


def test_clear_releases_embedded_qdrant_before_deleting_files(client):
    from src.retrieval.qdrant_retriever import QdrantRetriever

    retriever = QdrantRetriever(persist_dir=str(api_main.PERSIST_DIR))
    retriever.add_documents(["a"], ["text"], [{"source": "a.pdf"}], embeddings=[[1.0, 0.0]])
    fake_pipeline = MagicMock()
    fake_pipeline.retriever = retriever
    api_main._pipeline = fake_pipeline

    resp = client.delete("/clear")

    assert resp.status_code == 200
    assert api_main.PERSIST_DIR.exists()
    assert not any(api_main.PERSIST_DIR.iterdir())
    assert api_main._pipeline is None
