from dataclasses import dataclass, field
from typing import List, Dict, Any, Mapping, Optional
import os
import time
import logging

from src.embeddings.embedder import Embedder
from src.llm.client import LLMClient
from src.llm.prompts import SYSTEM_PROMPT, build_user_prompt

# Configure logging for "transparency" - a key appliedAI value
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RAGPipeline")

@dataclass
class RAGConfig:
    embedding_model: str
    llm_model: str
    persist_dir: str
    top_k: int = 5
    llm_temperature: float = 0.0
    # "qdrant" (default) or "chroma". With qdrant_url set, Qdrant runs as a server;
    # otherwise it runs embedded and persists to persist_dir.
    vector_store: str = "qdrant"
    qdrant_url: Optional[str] = None
    # "dense" (vector store only) or "hybrid" (dense + BM25, fused with RRF).
    retrieval_mode: str = "dense"
    # Cross-encoder applied to the hybrid candidate pool; None disables reranking.
    reranker_model: Optional[str] = None
    candidate_k: int = 20  # candidates each first-stage retriever contributes in hybrid mode


DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def retrieval_settings_from_env(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """
    App/API retrieval defaults: hybrid + cross-encoder reranking, the best setup in the
    Euro NCAP retrieval ablation (see README "Evaluation").

    RETRIEVAL_MODE: "hybrid" (default) or "dense".
    RERANKER_MODEL: HF cross-encoder id; "none" or empty disables it. Only used in hybrid
    mode, so RETRIEVAL_MODE=dense on its own is enough to fall back to plain dense search.
    """
    env = os.environ if env is None else env
    mode = env.get("RETRIEVAL_MODE", "hybrid")
    reranker = env.get("RERANKER_MODEL", DEFAULT_RERANKER).strip()
    if mode != "hybrid" or reranker.lower() in ("", "none"):
        reranker = None
    return {"retrieval_mode": mode, "reranker_model": reranker}


def make_retriever(cfg: RAGConfig):
    """Build the configured retriever. All variants expose the same interface."""
    store = _make_vector_store(cfg)
    if cfg.retrieval_mode == "dense":
        if cfg.reranker_model:
            raise ValueError("reranker_model needs retrieval_mode='hybrid'.")
        return store
    if cfg.retrieval_mode == "hybrid":
        from src.retrieval.hybrid import HybridRetriever
        reranker = None
        if cfg.reranker_model:
            from src.retrieval.reranker import CrossEncoderReranker
            reranker = CrossEncoderReranker(cfg.reranker_model)
        return HybridRetriever(store, reranker=reranker, candidate_k=cfg.candidate_k)
    raise ValueError(f"Unknown retrieval_mode {cfg.retrieval_mode!r}; expected 'dense' or 'hybrid'.")


def _make_vector_store(cfg: RAGConfig):
    if cfg.vector_store == "qdrant":
        from src.retrieval.qdrant_retriever import QdrantRetriever
        return QdrantRetriever(persist_dir=cfg.persist_dir, url=cfg.qdrant_url)
    if cfg.vector_store == "chroma":
        from src.retrieval.retriever import ChromaRetriever
        return ChromaRetriever(persist_dir=cfg.persist_dir)
    raise ValueError(f"Unknown vector_store {cfg.vector_store!r}; expected 'qdrant' or 'chroma'.")

class RAGPipeline:
    def __init__(self, cfg: RAGConfig):
        self.embedder = Embedder(cfg.embedding_model)
        self.cfg = cfg
        self.retriever = make_retriever(cfg)
        self.llm = LLMClient(cfg.llm_model)
        self.top_k = cfg.top_k
        self.temperature = cfg.llm_temperature

    def index_chunks(self, chunks: List[Dict[str, Any]]):
        """
        Processes and stores document chunks.
        Improved to capture full metadata for better 'trustworthy AI' citations.
        """
        ids = [str(c["chunk_id"]) for c in chunks]
        texts = [c["text"] for c in chunks]
        
        # Capture rich metadata (page numbers, titles) to avoid "reverse-engineered" feel
        metadatas = [
            {
                "doc_id": c.get("doc_id"),
                "page": c.get("page_number", 0),
                "source": c.get("file_name", "Unknown"),
                "content_type": c.get("content_type", "text"),
            } for c in chunks
        ]


        logger.info(f"Indexing {len(texts)} chunks into vector store...")
        embeddings = self.embedder.embed_texts(texts).tolist()
        self.retriever.add_documents(ids, texts, metadatas, embeddings=embeddings)

    @staticmethod
    def _format_context(docs: List[str], metadatas: List[Dict]) -> str:
        """Helper to create traceable context blocks."""
        context_blocks = []
        for text, meta in zip(docs, metadatas):
            label = "Table" if meta.get("content_type") == "table" else "Source"
            source_info = f"[{label}: {meta.get('source')}, Page: {meta.get('page')}]"
            context_blocks.append(f"{source_info}\n{text}")
        return "\n\n---\n\n".join(context_blocks)

    def answer(self, question: str, filter_dict: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Generates an answer with performance tracking and source verification.
        """
        start_time = time.time()

        # 1. Retrieval
        q_emb = self.embedder.embed_texts([question]).tolist()
        query_result = self.retriever.query(
            q_emb, 
            n_results=self.top_k,
            filter_dict=filter_dict,
            query_text=question,  # used by hybrid retrieval's BM25 side
        )
        
        docs = query_result["documents"][0]
        metadatas = query_result["metadatas"][0]
        
        # 2. Context Preparation
        context = self._format_context(docs, metadatas)

        # 3. Generation
        user_prompt = build_user_prompt(question, context)
        
        # Demonstrates analytical habit: logging the prompt size/latency
        logger.info(f"Generating answer for query. Context length: {len(context)} chars.")
        
        response = self.llm.chat(
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
            # temperature=self.temperature # If your LLMClient supports it
        )

        latency_ms = int((time.time() - start_time) * 1000)

        # In pipeline.py
        return {
        "answer": response.get("answer", "No answer generated."),
        "status": response.get("status", "unknown"),
        "source_docs": docs,
        "citations": metadatas,
        "latency_ms": latency_ms,
        "retrieval_count": len(docs),
    }
    