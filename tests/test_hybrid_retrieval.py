import pytest

from src.rag_pipeline.pipeline import DEFAULT_RERANKER, RAGConfig, make_retriever, retrieval_settings_from_env
from src.retrieval.bm25 import BM25Retriever, tokenize
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.qdrant_retriever import QdrantRetriever
from src.retrieval.types import SearchResult


def R(doc_id, score=0.0, **meta):
    return SearchResult(doc_id, f"text {doc_id}", score, meta)


# --- BM25 -------------------------------------------------------------------

DOCS = [
    {"id": "a", "text": "Training used 8 NVIDIA P100 GPUs.", "metadata": {"source": "x.pdf"}},
    {"id": "b", "text": "Self-attention relates positions in a sequence.", "metadata": {"source": "x.pdf"}},
    {"id": "c", "text": "The P100 has 16GB of memory.", "metadata": {"source": "y.pdf"}},
]


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Self-attention, P100!") == ["self", "attention", "p100"]


def test_bm25_finds_exact_terms_and_skips_non_matching_chunks():
    results = BM25Retriever(DOCS).search("p100 gpus", top_k=10)
    assert [r.doc_id for r in results] == ["a", "c"]  # "a" matches both terms
    assert results[0].metadata == {"source": "x.pdf"}


def test_bm25_applies_metadata_filter():
    results = BM25Retriever(DOCS).search("p100", filter_dict={"source": "y.pdf"})
    assert [r.doc_id for r in results] == ["c"]


def test_bm25_upsert_replaces_by_id_and_clear_empties():
    bm25 = BM25Retriever(DOCS)
    bm25.add([{"id": "a", "text": "now about cooking"}])
    assert len(bm25) == 3
    assert [r.doc_id for r in bm25.search("p100")] == ["c"]

    bm25.clear()
    assert bm25.search("p100") == []


def test_bm25_empty_index_and_empty_query():
    assert BM25Retriever().search("anything") == []
    assert BM25Retriever(DOCS).search("!!!") == []


# --- RRF --------------------------------------------------------------------

def test_rrf_scores_and_order():
    fused = reciprocal_rank_fusion([[R("a"), R("b")], [R("b"), R("c")]], k=60)

    assert [r.doc_id for r in fused] == ["b", "a", "c"]  # b is in both lists
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)


def test_rrf_keeps_metadata_and_handles_empty_lists():
    fused = reciprocal_rank_fusion([[], [R("a", page=3)]])
    assert fused[0].metadata == {"page": 3}
    assert reciprocal_rank_fusion([[], []]) == []


# --- Hybrid retriever ------------------------------------------------------

IDS = ["gpu", "attn", "food"]
TEXTS = ["Training used 8 NVIDIA P100 GPUs.", "Self-attention relates positions.", "Sourdough needs a starter."]
METAS = [{"page": 1}, {"page": 2}, {"page": 3}]
VECTORS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


@pytest.fixture
def store():
    s = QdrantRetriever()  # in-memory
    s.add_documents(IDS, TEXTS, METAS, embeddings=VECTORS)
    yield s
    s.close()


def test_bm25_rescues_exact_term_the_embedding_misses(store):
    hybrid = HybridRetriever(store)  # BM25 rebuilt from the chunks already in the store
    # The query vector points at "attn", but the text names the P100 exactly.
    result = hybrid.query([[0.0, 1.0, 0.0]], n_results=2, query_text="P100")

    assert set(result["ids"][0]) == {"attn", "gpu"}
    assert set(result) == {"ids", "documents", "metadatas", "scores"}
    assert result["metadatas"][0][result["ids"][0].index("gpu")] == {"page": 1}


def test_hybrid_add_documents_updates_both_indexes(store):
    hybrid = HybridRetriever(store)
    hybrid.add_documents(["new"], ["Mixture of experts routing"], [{"page": 9}], embeddings=[[0.5, 0.5, 0.0]])

    assert hybrid.count() == 4
    assert hybrid.query([[0.0, 0.0, 1.0]], n_results=1, query_text="experts")["ids"][0] != []
    assert "new" in [r.doc_id for r in hybrid.bm25.search("experts")]


def test_hybrid_filter_applies_to_both_sides(store):
    hybrid = HybridRetriever(store)
    result = hybrid.query([[1.0, 0.0, 0.0]], n_results=5, query_text="P100", filter_dict={"page": 2})
    assert result["ids"][0] == ["attn"]


def test_hybrid_uses_reranker_on_fused_pool(store):
    class ReverseAlphabetical:
        def rerank(self, query, candidates, top_k):
            return sorted(candidates, key=lambda c: c.doc_id, reverse=True)[:top_k]

    hybrid = HybridRetriever(store, reranker=ReverseAlphabetical())
    result = hybrid.query([[1.0, 0.0, 0.0]], n_results=2, query_text="P100")
    assert result["ids"][0] == ["gpu", "food"]


def test_hybrid_clear_empties_both_indexes(store):
    hybrid = HybridRetriever(store)
    hybrid.clear()
    assert hybrid.count() == 0
    assert hybrid.bm25.search("P100") == []


def test_hybrid_requires_query_text(store):
    with pytest.raises(ValueError):
        HybridRetriever(store).query([[1.0, 0.0, 0.0]])


def test_make_retriever_builds_hybrid_and_rejects_rerank_without_hybrid(tmp_path):
    r = make_retriever(RAGConfig("x", "y", str(tmp_path), retrieval_mode="hybrid"))
    assert isinstance(r, HybridRetriever) and r.reranker is None
    r.close()

    with pytest.raises(ValueError):
        make_retriever(RAGConfig("x", "y", str(tmp_path / "2"), reranker_model="some/model"))


# --- App/API defaults -------------------------------------------------------

def test_env_defaults_to_hybrid_with_reranker():
    assert retrieval_settings_from_env({}) == {"retrieval_mode": "hybrid", "reranker_model": DEFAULT_RERANKER}


@pytest.mark.parametrize("value", ["none", "None", ""])
def test_env_reranker_can_be_disabled(value):
    assert retrieval_settings_from_env({"RERANKER_MODEL": value})["reranker_model"] is None


def test_env_dense_mode_drops_default_reranker():
    # RETRIEVAL_MODE=dense alone must give a valid config (make_retriever rejects dense + reranker).
    assert retrieval_settings_from_env({"RETRIEVAL_MODE": "dense"}) == {"retrieval_mode": "dense", "reranker_model": None}
