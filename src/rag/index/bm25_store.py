from __future__ import annotations

import logging
import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

from rag.index.vector_store import ScoredChunk
from rag.ingest.loader import Document

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenization for BM25."""
    return text.lower().split()


class BM25Store:
    """Sparse BM25 index with pickle persistence."""

    def __init__(self, index_path: Path | None = None):
        self.index_path = index_path
        self._index: BM25Okapi | None = None
        self._chunks: list[dict] = []

    def build(self, chunks: list[Document]) -> None:
        """Build BM25 index from document chunks."""
        self._chunks = [
            {
                "chunk_id": c.chunk_id,
                "text": c.content,
                "source_file": c.metadata.source_file,
                "title": c.metadata.title,
                "page_number": c.metadata.page_number,
            }
            for c in chunks
        ]

        tokenized = [_tokenize(c.content) for c in chunks]
        self._index = BM25Okapi(tokenized)
        logger.info(f"Built BM25 index with {len(chunks)} chunks")

        if self.index_path:
            self.save(self.index_path)

    def save(self, path: Path) -> None:
        """Persist index and chunk metadata to disk."""
        data = {"index": self._index, "chunks": self._chunks}
        with open(path, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"Saved BM25 index to {path}")

    def load(self, path: Path) -> None:
        """Load index from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)  # noqa: S301
        self._index = data["index"]
        self._chunks = data["chunks"]
        logger.info(f"Loaded BM25 index ({len(self._chunks)} chunks) from {path}")

    def search(self, query: str, top_k: int = 20) -> list[ScoredChunk]:
        """BM25 search over indexed chunks."""
        if self._index is None:
            raise RuntimeError("BM25 index not built or loaded")

        tokenized_query = _tokenize(query)
        scores = self._index.get_scores(tokenized_query)

        # Get top-k indices sorted by score
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in ranked_indices:
            if scores[idx] <= 0:
                break
            chunk = self._chunks[idx]
            results.append(
                ScoredChunk(
                    chunk_id=chunk["chunk_id"],
                    text=chunk["text"],
                    score=float(scores[idx]),
                    source_file=chunk["source_file"],
                    title=chunk["title"],
                    page_number=chunk.get("page_number"),
                )
            )

        return results

    def count(self) -> int:
        return len(self._chunks)
