import logging
from typing import Any, Dict, List, Optional

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.types import SearchResult

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Dense + BM25 retrieval, merged with Reciprocal Rank Fusion, optionally reranked.

        query ─┬─ dense (vector store) top candidate_k ─┐
               └─ BM25 (keywords)      top candidate_k ─┴─ RRF ─ [cross-encoder] ─ top n

    Wraps a vector store (QdrantRetriever or ChromaRetriever) and exposes the same
    interface, so RAGPipeline uses it unchanged. Dense search catches paraphrases;
    BM25 catches exact terms embeddings blur (model names, acronyms, numbers, symbols).

    The vector store stays the source of truth: the in-memory BM25 index is rebuilt
    from it on startup and kept in sync on every add/clear.
    """

    def __init__(
        self,
        dense,
        reranker=None,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ):
        self.dense = dense
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.bm25 = BM25Retriever(dense.all_documents())
        logger.info(f"Hybrid retriever ready: BM25 index rebuilt from {len(self.bm25)} stored chunks.")

    def add_documents(
        self,
        ids: List[str],
        texts: List[str],
        metadatas: List[Dict],
        embeddings: Optional[List[List[float]]] = None,
    ) -> None:
        self.dense.add_documents(ids, texts, metadatas, embeddings=embeddings)
        self.bm25.add([{"id": i, "text": t, "metadata": m} for i, t, m in zip(ids, texts, metadatas)])

    def query(
        self,
        query_embeddings: List[List[float]],
        n_results: int = 5,
        filter_dict: Optional[Dict] = None,
        query_text: Optional[str] = None,
    ) -> Dict[str, List[List[Any]]]:
        """
        Same layout as the vector stores' query(), with "scores" (higher is better: RRF or
        reranker scores) in place of "distances". Needs query_text for the BM25 side.
        """
        if query_text is None:
            raise ValueError("HybridRetriever.query needs query_text for the BM25 side.")
        if len(query_embeddings) != 1:
            raise ValueError("HybridRetriever.query takes exactly one query embedding.")

        pool = max(self.candidate_k, n_results)
        dense_hits = self._dense_results(query_embeddings, pool, filter_dict)
        sparse_hits = self.bm25.search(query_text, top_k=pool, filter_dict=filter_dict)
        fused = reciprocal_rank_fusion([dense_hits, sparse_hits], k=self.rrf_k)[:pool]

        if self.reranker is not None:
            final = self.reranker.rerank(query_text, fused, top_k=n_results)
        else:
            final = fused[:n_results]

        return {
            "ids": [[r.doc_id for r in final]],
            "documents": [[r.text for r in final]],
            "metadatas": [[r.metadata for r in final]],
            "scores": [[r.score for r in final]],
        }

    def _dense_results(self, query_embeddings, n, filter_dict) -> List[SearchResult]:
        raw = self.dense.query(query_embeddings, n_results=n, filter_dict=filter_dict)
        return [
            SearchResult(doc_id, text, 1.0 - dist, meta or {})
            for doc_id, text, meta, dist in zip(
                raw["ids"][0], raw["documents"][0], raw["metadatas"][0], raw["distances"][0]
            )
        ]

    def count(self) -> int:
        return self.dense.count()

    def all_documents(self) -> List[Dict[str, Any]]:
        return self.dense.all_documents()

    def clear(self) -> None:
        self.dense.clear()
        self.bm25.clear()

    def close(self) -> None:
        self.dense.close()

    @property
    def is_remote(self) -> bool:
        return getattr(self.dense, "is_remote", False)
