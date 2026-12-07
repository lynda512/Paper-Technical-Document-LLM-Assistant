from typing import Dict, List

from src.retrieval.types import SearchResult


def reciprocal_rank_fusion(ranked_lists: List[List[SearchResult]], k: int = 60) -> List[SearchResult]:
    """
    Merge ranked result lists with Reciprocal Rank Fusion: score(d) = sum 1 / (k + rank).

    Only ranks are used, so BM25 scores and cosine similarities never need to be put
    on a common scale. A chunk found by several retrievers accumulates score from each.

    Args:
        ranked_lists: result lists, each sorted best-first.
        k: damping constant (60 in the original paper); smaller k gives top ranks more weight.

    Returns:
        One list sorted by fused score, best first, with `score` set to the RRF score.
    """
    fused_scores: Dict[str, float] = {}
    first_seen: Dict[str, SearchResult] = {}

    for ranked_list in ranked_lists:
        for rank, result in enumerate(ranked_list, start=1):
            fused_scores[result.doc_id] = fused_scores.get(result.doc_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(result.doc_id, result)

    # Python's sort is stable, so ties keep first-seen order (earlier lists win ties).
    ranked_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)
    return [
        SearchResult(doc_id, first_seen[doc_id].text, fused_scores[doc_id], first_seen[doc_id].metadata)
        for doc_id in ranked_ids
    ]
