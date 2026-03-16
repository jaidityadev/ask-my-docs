from __future__ import annotations

import logging

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from rag.ingest.loader import Document

logger = logging.getLogger(__name__)


class ScoredChunk:
    """A retrieved chunk with its relevance score."""

    __slots__ = ("chunk_id", "text", "score", "source_file", "title", "page_number")

    def __init__(
        self,
        chunk_id: str,
        text: str,
        score: float,
        source_file: str,
        title: str,
        page_number: int | None,
    ):
        self.chunk_id = chunk_id
        self.text = text
        self.score = score
        self.source_file = source_file
        self.title = title
        self.page_number = page_number

    def __repr__(self) -> str:
        return f"ScoredChunk(id={self.chunk_id}, score={self.score:.4f}, source={self.source_file})"


class VectorStore:
    """Qdrant-backed vector store with sentence-transformer embeddings."""

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        embedder: SentenceTransformer,
    ):
        self.client = client
        self.collection = collection
        self.embedder = embedder
        self._embedding_dim = embedder.get_sentence_embedding_dimension()

    def ensure_collection(self) -> None:
        """Create collection if it doesn't exist."""
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection not in collections:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=self._embedding_dim,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(f"Created collection '{self.collection}' (dim={self._embedding_dim})")

    def upsert(self, chunks: list[Document], batch_size: int = 64) -> int:
        """Embed and upsert chunks into Qdrant. Returns count of upserted points."""
        self.ensure_collection()

        texts = [c.content for c in chunks]
        embeddings = self.embedder.encode(texts, batch_size=batch_size, show_progress_bar=True)

        points = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            points.append(
                PointStruct(
                    id=i,
                    vector=embedding.tolist(),
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "text": chunk.content,
                        "source_file": chunk.metadata.source_file,
                        "title": chunk.metadata.title,
                        "page_number": chunk.metadata.page_number,
                        "chunk_index": chunk.chunk_index,
                    },
                )
            )

        # Upsert in batches
        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            self.client.upsert(collection_name=self.collection, points=batch)

        logger.info(f"Upserted {len(points)} chunks into '{self.collection}'")
        return len(points)

    def search(self, query: str, top_k: int = 20) -> list[ScoredChunk]:
        """Semantic search using query embedding."""
        query_embedding = self.embedder.encode(query).tolist()

        results = self.client.query_points(
            collection_name=self.collection,
            query=query_embedding,
            limit=top_k,
            with_payload=True,
        )

        scored_chunks = []
        for point in results.points:
            payload = point.payload
            scored_chunks.append(
                ScoredChunk(
                    chunk_id=payload["chunk_id"],
                    text=payload["text"],
                    score=point.score,
                    source_file=payload["source_file"],
                    title=payload["title"],
                    page_number=payload.get("page_number"),
                )
            )

        return scored_chunks

    def count(self) -> int:
        """Return number of points in the collection."""
        info = self.client.get_collection(self.collection)
        return info.points_count
