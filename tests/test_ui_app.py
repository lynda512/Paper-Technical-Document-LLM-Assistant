"""Streamlit app tests with Streamlit's AppTest harness; the RAG pipeline is a mock."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.config import get_settings

APP = str(Path(__file__).parents[1] / "src" / "ui" / "app.py")


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    st.cache_resource.clear()  # get_pipeline() is cached process-wide; drop earlier tests' mocks
    fake = MagicMock()
    fake.cfg.vector_store, fake.cfg.retrieval_mode, fake.cfg.reranker_model = "qdrant", "hybrid", None
    fake.answer.return_value = {"answer": "42", "citations": [], "source_docs": [], "latency_ms": 1, "retrieval_count": 0}
    with patch("src.rag_pipeline.pipeline.RAGPipeline", return_value=fake):
        yield fake
    get_settings.cache_clear()


@pytest.fixture
def pdf_bytes(make_pdf):
    return make_pdf("a.pdf", ["Hello world, this is a test page."]).read_bytes()


def run_app():
    return AppTest.from_file(APP, default_timeout=60).run()


def generate_button(at):
    return next(b for b in at.button if b.label == "Generate Insight")


def test_title_renders_once(pipeline):
    at = run_app()
    assert len(at.title) == 1
    assert not at.exception


def test_pdf_is_indexed_once_across_reruns(pipeline, pdf_bytes):
    at = run_app()
    at.file_uploader[0].upload("a.pdf", pdf_bytes, "application/pdf").run()
    at.text_input(key="question").input("What is this?").run()
    generate_button(at).click().run()
    generate_button(at).click().run()

    assert pipeline.index_chunks.call_count == 1  # not once per rerun
    assert pipeline.answer.call_count == 2
    assert any(s.value.startswith("Indexed") for s in at.main.success)


def test_new_file_content_is_indexed(pipeline, pdf_bytes, make_pdf):
    other = make_pdf("b.pdf", ["A different document."]).read_bytes()
    at = run_app()
    at.file_uploader[0].upload("a.pdf", pdf_bytes, "application/pdf").run()
    at.file_uploader[0].upload("b.pdf", other, "application/pdf").run()
    assert pipeline.index_chunks.call_count == 2


def test_clear_empties_store_and_uploader(pipeline, pdf_bytes):
    at = run_app()
    at.file_uploader[0].upload("a.pdf", pdf_bytes, "application/pdf").run()
    next(b for b in at.sidebar.button if b.label == "Clear Vector Database").click().run()

    pipeline.retriever.clear.assert_called_once()
    assert at.file_uploader[0].value is None  # file must not be re-indexed after clearing
    assert pipeline.index_chunks.call_count == 1
