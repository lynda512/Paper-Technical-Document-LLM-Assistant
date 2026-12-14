from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import DEFAULT_RERANKER, Settings

ENV_VARS = [
    "DATA_DIR", "CHUNK_SIZE", "CHUNK_OVERLAP", "EMBEDDING_MODEL", "TOP_K", "VECTOR_STORE",
    "QDRANT_URL", "RETRIEVAL_MODE", "RERANKER_MODEL", "CANDIDATE_K",
    "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL_NAME", "LLM_AUTO_RELOAD", "LLM_TIMEOUT",
    "ASR_MODEL", "ASR_LANGUAGE", "ASR_MAX_SECONDS", "STRIP_BOILERPLATE", "SKIP_FRONT_MATTER",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Isolate from the developer's shell and from any .env in the working directory."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def make(**env):
    return Settings(_env_file=None, **env)


def test_defaults_match_benchmark_winner():
    s = make()
    assert (s.chunk_size, s.chunk_overlap) == (1024, 256)
    assert s.retrieval_mode == "hybrid"
    assert s.reranker_model == DEFAULT_RERANKER
    assert s.vector_store == "qdrant" and s.qdrant_url is None
    assert s.persist_dir == Path("data") / "vector_store"


def test_reads_and_coerces_env_vars(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "512")
    monkeypatch.setenv("CHUNK_OVERLAP", "128")
    monkeypatch.setenv("TOP_K", "6")
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setenv("LLM_API_KEY", "secret")
    s = make()
    assert (s.chunk_size, s.chunk_overlap, s.top_k) == (512, 128, 6)
    assert s.qdrant_url == "http://qdrant:6333"
    assert "secret" not in repr(s)  # API key is a SecretStr
    assert s.llm_api_key.get_secret_value() == "secret"


@pytest.mark.parametrize("value", ["none", "None", "", "  "])
def test_reranker_can_be_disabled(monkeypatch, value):
    monkeypatch.setenv("RERANKER_MODEL", value)
    assert make().reranker_model is None


def test_dense_mode_drops_default_reranker(monkeypatch):
    # RETRIEVAL_MODE=dense alone must give a valid config (make_retriever rejects dense + reranker).
    monkeypatch.setenv("RETRIEVAL_MODE", "dense")
    assert make().reranker_model is None


@pytest.mark.parametrize("env", [
    {"RETRIEVAL_MODE": "hybird"},               # typo
    {"VECTOR_STORE": "faiss"},                  # unsupported backend
    {"CHUNK_SIZE": "abc"},                      # not a number
    {"CHUNK_SIZE": "256", "CHUNK_OVERLAP": "256"},  # overlap must be < size
    {"TOP_K": "0"},
])
def test_invalid_values_fail_at_startup(monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        make()


def test_rag_config_maps_settings_and_applies_overrides(tmp_path):
    s = make(chunk_size=512, chunk_overlap=128, top_k=7, llm_model_name="my-llm")
    cfg = s.rag_config(persist_dir=tmp_path, retrieval_mode="dense", reranker_model=None)

    assert cfg.persist_dir == str(tmp_path)
    assert cfg.top_k == 7
    assert cfg.llm_model == "my-llm"
    assert cfg.llm_api_key == "lm-studio"
    assert (cfg.retrieval_mode, cfg.reranker_model) == ("dense", None)


def test_env_example_documents_the_defaults():
    example = Settings(_env_file=Path(__file__).parents[1] / ".env.example")
    assert example.model_dump() == make().model_dump()
