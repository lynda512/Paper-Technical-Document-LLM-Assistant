from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class SearchResult:
    """One retrieved chunk, as passed between retrievers, fusion and reranking."""

    doc_id: str
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


def matches_filter(metadata: Dict[str, Any], filter_dict: Dict[str, Any] | None) -> bool:
    """Flat {field: value} equality filter, the same semantics the vector stores apply."""
    if not filter_dict:
        return True
    return all(metadata.get(key) == value for key, value in filter_dict.items())
