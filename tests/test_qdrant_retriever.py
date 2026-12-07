import pytest

from src.rag_pipeline.pipeline import RAGConfig, make_retriever
from src.retrieval.qdrant_retriever import QdrantRetriever

# Tiny hand-made 3-d "embeddings" so the expected ranking is obvious.
IDS = ["paper_p1_a", "paper_p2_b", "other_p1_c"]
TEXTS = ["about transformers", "about attention", "about cooking"]
METAS = [
    {"source": "paper.pdf", "page": 1, "content_type": "text"},
    {"source": "paper.pdf", "page": 2, "content_type": "table"},
    {"source": "other.pdf", "page": 1, "content_type": "text"},
]
VECTORS = [[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]]


@pytest.fixture
def retriever():
    r = QdrantRetriever()  # in-memory
    r.add_documents(IDS, TEXTS, METAS, embeddings=VECTORS)
    yield r
    r.close()


def test_query_ranks_by_cosine_similarity_and_returns_chroma_shape(retriever):
    result = retriever.query([[1.0, 0.0, 0.0]], n_results=2)

    assert set(result) == {"ids", "documents", "metadatas", "distances"}
    assert result["ids"][0] == ["paper_p1_a", "paper_p2_b"]
    assert result["documents"][0] == ["about transformers", "about attention"]
    assert result["metadatas"][0][0] == METAS[0]  # internal fields are not leaked
    assert result["distances"][0][0] == pytest.approx(0.0, abs=1e-6)
    assert result["distances"][0][0] < result["distances"][0][1]


def test_query_applies_metadata_filter(retriever):
    result = retriever.query([[1.0, 0.0, 0.0]], n_results=5, filter_dict={"source": "other.pdf"})
    assert result["ids"][0] == ["other_p1_c"]


def test_upsert_with_same_chunk_id_does_not_duplicate(retriever):
    retriever.add_documents(["paper_p1_a"], ["updated text"], [METAS[0]], embeddings=[VECTORS[0]])

    assert retriever.count() == 3
    assert retriever.query([[1.0, 0.0, 0.0]], n_results=1)["documents"][0] == ["updated text"]


def test_query_on_empty_store_returns_empty_lists():
    r = QdrantRetriever()
    assert r.query([[1.0, 0.0, 0.0]], n_results=3) == {
        "ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]
    }


def test_clear_removes_everything_and_store_is_reusable(retriever):
    retriever.clear()
    assert retriever.count() == 0
    assert retriever.query([[1.0, 0.0, 0.0]])["ids"] == [[]]

    retriever.add_documents(IDS[:1], TEXTS[:1], METAS[:1], embeddings=VECTORS[:1])
    assert retriever.count() == 1


def test_add_documents_requires_embeddings():
    with pytest.raises(ValueError):
        QdrantRetriever().add_documents(IDS, TEXTS, METAS)


def test_local_mode_persists_to_disk(tmp_path):
    r = QdrantRetriever(persist_dir=str(tmp_path))
    r.add_documents(IDS, TEXTS, METAS, embeddings=VECTORS)
    r.close()

    reopened = QdrantRetriever(persist_dir=str(tmp_path))
    assert reopened.count() == 3
    reopened.close()


def test_make_retriever_selects_backend(tmp_path):
    cfg = RAGConfig(embedding_model="x", llm_model="y", persist_dir=str(tmp_path))
    r = make_retriever(cfg)
    assert isinstance(r, QdrantRetriever)
    r.close()

    with pytest.raises(ValueError):
        make_retriever(RAGConfig(embedding_model="x", llm_model="y", persist_dir=str(tmp_path), vector_store="faiss"))


def test_local_mode_clear_then_reindex(tmp_path):
    r = QdrantRetriever(persist_dir=str(tmp_path))
    r.add_documents(IDS, TEXTS, METAS, embeddings=VECTORS)
    r.clear()
    r.add_documents(IDS[:2], TEXTS[:2], METAS[:2], embeddings=VECTORS[:2])
    assert r.count() == 2
    r.close()
