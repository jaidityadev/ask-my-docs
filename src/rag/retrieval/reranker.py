from __future__ import annotations

import logging

from sentence_transformers import CrossEncoder

from rag.index.vector_store import ScoredChunk

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Rerank retrieved chunks using a cross-encoder model.

    Cross-encoders process query-document pairs jointly (not independently
    like bi-encoders), producing more accurate relevance scores at the cost
    of higher latency. This is why we apply reranking to a small candidate
    set (e.g., top 10 → top 5) rather than the full corpus.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)
        logger.info(f"Loaded cross-encoder: {model_name}")

    def rerank(
        self,
        query: str,
        chunks: list[ScoredChunk],
        top_n: int = 5,
    ) -> list[ScoredChunk]:
        """Rerank chunks by cross-encoder relevance score.

        Args:
            query: The user's question.
            chunks: Candidate chunks from initial retrieval.
            top_n: Number of top results to return after reranking.

        Returns:
            Top-N chunks sorted by cross-encoder score.
        """
        if not chunks:
            return []

        pairs = [(query, chunk.text) for chunk in chunks]
        scores = self.model.predict(pairs)

        # Create new ScoredChunks with cross-encoder scores
        reranked = []
        for chunk, score in zip(chunks, scores):
            reranked.append(
                ScoredChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=float(score),
                    source_file=chunk.source_file,
                    title=chunk.title,
                    page_number=chunk.page_number,
                )
            )

        reranked.sort(key=lambda c: c.score, reverse=True)
        return reranked[:top_n]
