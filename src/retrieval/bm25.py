import re
from typing import Any, Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from src.retrieval.types import SearchResult, matches_filter

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> List[str]:
    # Word characters only, so "attention," and "attention" match; keeps identifiers
    # like "p100" or "bge_m3" intact, which is where keyword search beats embeddings.
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """
    Keyword (sparse) retriever over chunk texts.

    The index lives in memory and is rebuilt on every add, which is fine for a few
    thousand chunks; moving it out of application memory is tracked in issue #17.
    """

    def __init__(self, documents: Optional[List[Dict[str, Any]]] = None):
        """documents: list of {"id": str, "text": str, "metadata": dict (optional)}"""
        self._docs: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []
        self._index: Optional[BM25Okapi] = None
        if documents:
            self.add(documents)

    def __len__(self) -> int:
        return len(self._order)

    def add(self, documents: List[Dict[str, Any]]) -> None:
        """Add or replace documents by id (same upsert semantics as the vector stores)."""
        for doc in documents:
            if doc["id"] not in self._docs:
                self._order.append(doc["id"])
            self._docs[doc["id"]] = {
                "text": doc["text"],
                "metadata": doc.get("metadata") or {},
                "tokens": tokenize(doc["text"]),
            }
        self._rebuild()

    def clear(self) -> None:
        self._docs, self._order, self._index = {}, [], None

    def _rebuild(self) -> None:
        corpus = [self._docs[doc_id]["tokens"] for doc_id in self._order]
        self._index = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, top_k: int = 20, filter_dict: Optional[Dict] = None) -> List[SearchResult]:
        """Top-k chunks by BM25 score; chunks sharing no term with the query are left out."""
        tokens = set(tokenize(query))
        if self._index is None or not tokens:
            return []
        scores = self._index.get_scores(list(tokens))

        results = []
        for idx in np.argsort(scores)[::-1]:
            # Not `> 0`: BM25Okapi's IDF can go negative for terms in most chunks of a
            # small corpus, so a matching chunk is one that shares a query term.
            doc_id = self._order[idx]
            doc = self._docs[doc_id]
            if tokens.isdisjoint(doc["tokens"]):
                continue
            if not matches_filter(doc["metadata"], filter_dict):
                continue
            results.append(SearchResult(doc_id, doc["text"], float(scores[idx]), dict(doc["metadata"])))
            if len(results) == top_k:
                break
        return results
