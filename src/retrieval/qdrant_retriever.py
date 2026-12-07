import uuid
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

# Qdrant point ids must be unsigned ints or UUIDs, while our chunk ids are strings
# like "paper_p3_ab12cd34". Deriving a UUIDv5 from the chunk id keeps upserts
# idempotent (same chunk -> same point), and the original id is kept in the payload.
_ID_NAMESPACE = uuid.UUID("6f1c2a52-4f0e-4a43-9a51-2b8d3c7e9f10")


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def _to_qdrant_filter(filter_dict: Optional[Dict[str, Any]]) -> Optional[Filter]:
    """Translate a flat {field: value} equality filter into a Qdrant Filter."""
    if not filter_dict:
        return None
    return Filter(
        must=[FieldCondition(key=key, match=MatchValue(value=value)) for key, value in filter_dict.items()]
    )


class QdrantRetriever:
    """
    Dense retriever backed by Qdrant, using cosine similarity.

    Exposes the same interface as ChromaRetriever (add_documents / query / clear / close),
    and query() returns the same Chroma-style dict, so RAGPipeline works with either backend.

    Connection modes:
      - url="http://localhost:6333"  -> a Qdrant server (e.g. the docker-compose service)
      - persist_dir="data/..."        -> embedded local mode, persisted on disk, no server needed
      - neither                       -> in-memory (tests)
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: str = "papers",
        url: Optional[str] = None,
    ):
        self.is_remote = bool(url)
        if url:
            self.client = QdrantClient(url=url)
        elif persist_dir:
            self.client = QdrantClient(path=persist_dir)
        else:
            self.client = QdrantClient(location=":memory:")
        self.collection_name = collection_name

    def _ensure_collection(self, vector_size: int) -> None:
        # Qdrant needs the vector size up front, so the collection is created
        # lazily on the first insert, from the size of the embeddings themselves.
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

    def add_documents(
        self,
        ids: List[str],
        texts: List[str],
        metadatas: List[Dict],
        embeddings: Optional[List[List[float]]] = None,
    ) -> None:
        if embeddings is None:
            raise ValueError("QdrantRetriever needs precomputed embeddings.")
        if not ids:
            return
        self._ensure_collection(len(embeddings[0]))

        points = [
            PointStruct(
                id=_point_id(chunk_id),
                vector=vector,
                payload={**meta, "chunk_id": chunk_id, "text": text},
            )
            for chunk_id, text, meta, vector in zip(ids, texts, metadatas, embeddings)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)

    def query(
        self,
        query_embeddings: List[List[float]],
        n_results: int = 5,
        filter_dict: Optional[Dict] = None,
        query_text: Optional[str] = None,
    ) -> Dict[str, List[List[Any]]]:
        """
        Returns {"ids", "documents", "metadatas", "distances"}, each a list with one
        inner list per query embedding (same layout as Chroma's query result).
        Distances are cosine distances (1 - similarity), so lower is closer.
        """
        result: Dict[str, List[List[Any]]] = {"ids": [], "documents": [], "metadatas": [], "distances": []}
        collection_exists = self.client.collection_exists(self.collection_name)
        qdrant_filter = _to_qdrant_filter(filter_dict)

        for vector in query_embeddings:
            hits = []
            if collection_exists:
                hits = self.client.query_points(
                    collection_name=self.collection_name,
                    query=vector,
                    limit=n_results,
                    query_filter=qdrant_filter,
                    with_payload=True,
                ).points

            ids, docs, metas, dists = [], [], [], []
            for hit in hits:
                payload = dict(hit.payload or {})
                ids.append(payload.pop("chunk_id", str(hit.id)))
                docs.append(payload.pop("text", ""))
                metas.append(payload)
                dists.append(1.0 - hit.score)
            result["ids"].append(ids)
            result["documents"].append(docs)
            result["metadatas"].append(metas)
            result["distances"].append(dists)
        return result

    def all_documents(self, batch_size: int = 256) -> List[Dict[str, Any]]:
        """Every stored chunk as {"id", "text", "metadata"} (used to rebuild the BM25 index)."""
        if not self.client.collection_exists(self.collection_name):
            return []
        docs, offset = [], None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = dict(point.payload or {})
                docs.append({
                    "id": payload.pop("chunk_id", str(point.id)),
                    "text": payload.pop("text", ""),
                    "metadata": payload,
                })
            if offset is None:
                return docs

    def count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return self.client.count(self.collection_name).count

    def clear(self) -> None:
        """
        Delete every indexed chunk, keeping the (empty) collection.

        Deletes points rather than the collection: embedded Qdrant keeps a dropped
        collection's storage file open, so on Windows it can't be removed, and a
        recreated collection would load the old chunks back.
        """
        if self.client.collection_exists(self.collection_name):
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(filter=Filter()),  # empty filter matches all points
            )

    def close(self) -> None:
        """Release the client. In local mode this frees the lock on persist_dir."""
        self.client.close()
