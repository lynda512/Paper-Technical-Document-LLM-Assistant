import logging
from dataclasses import replace
from typing import List, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import DEFAULT_RERANKER
from src.retrieval.types import SearchResult

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Re-scores (query, chunk) pairs with a cross-encoder.

    Unlike the bi-encoder used for dense retrieval, a cross-encoder reads the query and
    the chunk together, which is more accurate but too slow to run over the whole corpus,
    so it is applied only to the small candidate pool the first stage returns.

    The default model is small enough for CPU. On the Euro NCAP benchmark
    "Alibaba-NLP/gte-reranker-modernbert-base" ranks better (MRR@5 0.891 vs 0.845) but is
    about 8x slower on CPU; see docs/evaluation.md, "Reranker comparison".
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER,
        device: Optional[str] = None,
        batch_size: int = 16,
        max_length: int = 512,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_length = max_length
        logger.info(f"Loading reranker '{model_name}' on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def score(self, query: str, texts: List[str]) -> List[float]:
        """Relevance logits, one per text; higher means more relevant."""
        scores: List[float] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            inputs = self.tokenizer(
                [query] * len(batch),
                batch,
                padding=True,
                truncation="only_second",  # trim the chunk, never the question
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**inputs).logits
            # Single-logit models give shape (batch, 1); two-class ones (batch, 2) -> use "relevant".
            scores.extend((logits[:, -1] if logits.shape[-1] > 1 else logits.squeeze(-1)).tolist())
        return scores

    def rerank(self, query: str, candidates: List[SearchResult], top_k: int = 5) -> List[SearchResult]:
        """Return the top_k candidates by cross-encoder score, with `score` replaced by it."""
        if not candidates:
            return []
        scores = self.score(query, [c.text for c in candidates])
        rescored = [replace(c, score=s) for c, s in zip(candidates, scores)]
        return sorted(rescored, key=lambda c: c.score, reverse=True)[:top_k]
