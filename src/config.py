"""
Application settings: the single place the app, the API and the evaluation read
their configuration from.

Values come from environment variables (or a `.env` file in the working
directory), named after the fields in upper case: CHUNK_SIZE, RETRIEVAL_MODE,
LLM_BASE_URL, ... Everything is validated at startup, so a typo such as
RETRIEVAL_MODE=hybird fails immediately with a clear error instead of
surfacing later as odd retrieval behaviour. See `.env.example` for all options.
"""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Storage ------------------------------------------------------------
    data_dir: Path = Path("data")

    # --- Chunking -----------------------------------------------------------
    # 1024 / 256 is the best setup in the Euro NCAP retrieval benchmark
    # (hybrid + rerank, overlap = chunk_size // 4, as in the eval sweep).
    chunk_size: int = Field(1024, ge=64)
    chunk_overlap: int = Field(256, ge=0)

    # --- PDF cleaning (src/ingestion/cleaning.py) ----------------------------
    strip_boilerplate: bool = True   # running headers/footers and page numbers
    skip_front_matter: bool = True   # cover, copyright and table-of-contents pages

    # --- Retrieval ----------------------------------------------------------
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = Field(5, ge=1, le=50)  # matches the k the benchmark reports
    vector_store: Literal["qdrant", "chroma"] = "qdrant"
    qdrant_url: Optional[str] = None  # unset: embedded Qdrant under data_dir/vector_store
    retrieval_mode: Literal["hybrid", "dense"] = "hybrid"
    reranker_model: Optional[str] = DEFAULT_RERANKER  # "none" or empty disables reranking
    candidate_k: int = Field(20, ge=1)
    # Split multi-part questions into sub-questions with the LLM, one retrieval each.
    # Better retrieval for questions spanning sections, at one extra LLM call per question.
    query_decomposition: bool = False

    # --- Speech input (Whisper via HF transformers) ---------------------------
    asr_model: str = "openai/whisper-base"
    asr_language: Optional[str] = "en"  # "none" or empty: let Whisper detect the language
    asr_max_seconds: float = Field(60.0, gt=0, le=600)

    # --- LLM (any OpenAI-compatible server, e.g. LM Studio) -----------------
    llm_base_url: str = "http://127.0.0.1:1234/v1"
    llm_api_key: SecretStr = SecretStr("lm-studio")
    llm_model_name: str = "meta-llama-3-8b-instruct"
    # When the model fails every request (LM Studio's broken KV-cache/GPU state), reload it
    # with LM Studio's `lms` CLI and retry once. Only works with LM Studio on this machine.
    llm_auto_reload: bool = False
    # Seconds to wait for one answer. An 8B model on a laptop GPU or CPU can take minutes.
    llm_timeout: float = Field(300.0, gt=0)

    @field_validator("qdrant_url", "reranker_model", "asr_language", mode="before")
    @classmethod
    def _blank_or_none_means_unset(cls, value):
        if isinstance(value, str) and value.strip().lower() in ("", "none"):
            return None
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than chunk_size ({self.chunk_size})."
            )
        # The reranker re-scores the hybrid candidate pool; plain dense search has none,
        # so RETRIEVAL_MODE=dense on its own is enough to switch to dense-only.
        if self.retrieval_mode == "dense":
            self.reranker_model = None
        return self

    @property
    def clean_options(self) -> dict:
        """Keyword arguments for pdf_loader.load_pdf_pages / load_pdfs_from_dir."""
        return {"strip_boilerplate": self.strip_boilerplate, "skip_front_matter": self.skip_front_matter}

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw_papers"

    @property
    def persist_dir(self) -> Path:
        return self.data_dir / "vector_store"

    def rag_config(self, persist_dir: Optional[Path] = None, **overrides):
        """Build the pipeline's RAGConfig from these settings; `overrides` win (used by the eval sweep)."""
        from src.rag_pipeline.pipeline import RAGConfig  # lazy: keeps this module free of model imports

        cfg = RAGConfig(
            embedding_model=self.embedding_model,
            llm_model=self.llm_model_name,
            persist_dir=str(persist_dir or self.persist_dir),
            top_k=self.top_k,
            vector_store=self.vector_store,
            qdrant_url=self.qdrant_url,
            retrieval_mode=self.retrieval_mode,
            reranker_model=self.reranker_model,
            candidate_k=self.candidate_k,
            query_decomposition=self.query_decomposition,
            llm_base_url=self.llm_base_url,
            llm_api_key=self.llm_api_key.get_secret_value(),
            llm_auto_reload=self.llm_auto_reload,
            llm_timeout=self.llm_timeout,
        )
        return replace(cfg, **overrides)

    def transcriber(self):
        """Build the Whisper transcriber for spoken questions (loads the model)."""
        from src.asr.transcriber import WhisperTranscriber  # lazy: loads torch/transformers

        return WhisperTranscriber(self.asr_model, language=self.asr_language, max_seconds=self.asr_max_seconds)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, read once."""
    return Settings()
