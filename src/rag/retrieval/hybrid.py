from __future__ import annotations

from collections import defaultdict

from rag.index.bm25_store import BM25Store
from rag.index.vector_store import ScoredChunk, VectorStore


def reciprocal_rank_fusion(
    ranked_lists: list[list[ScoredChunk]],
    k: int = 60,
) -> list[ScoredChunk]:
    """Merge multiple ranked lists using Reciprocal Rank Fusion (RRF).

    RRF score = sum over lists of 1 / (k + rank).
    This is rank-based, so it doesn't require score normalization
    between different retrieval methods (e.g., BM25 scores vs cosine similarity).

    Args:
        ranked_lists: Multiple ranked result lists to fuse.
        k: RRF constant (default 60, from the original paper).

    Returns:
        Fused list sorted by RRF score descending.
    """
    rrf_scores: dict[str, float] = defaultdict(float)
    chunk_map: dict[str, ScoredChunk] = {}

    for ranked_list in ranked_lists:
        for rank, chunk in enumerate(ranked_list):
            rrf_scores[chunk.chunk_id] += 1.0 / (k + rank + 1)
            # Keep the chunk with the highest original score for metadata
            if chunk.chunk_id not in chunk_map or chunk.score > chunk_map[chunk.chunk_id].score:
                chunk_map[chunk.chunk_id] = chunk

    # Sort by RRF score
    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

    results = []
    for chunk_id in sorted_ids:
        chunk = chunk_map[chunk_id]
        results.append(
            ScoredChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=rrf_scores[chunk_id],
                source_file=chunk.source_file,
                title=chunk.title,
                page_number=chunk.page_number,
            )
        )

    return results


class HybridRetriever:
    """Combines vector search and BM25 using Reciprocal Rank Fusion."""

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_store: BM25Store,
        rrf_k: int = 60,
    ):
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.rrf_k = rrf_k

    def search(
        self,
        query: str,
        top_k: int = 20,
        use_hybrid: bool = True,
    ) -> list[ScoredChunk]:
        """Retrieve chunks using hybrid or vector-only search.

        Args:
            query: The search query.
            top_k: Number of results to return after fusion.
            use_hybrid: If True, fuse BM25 + vector. If False, vector only.

        Returns:
            Ranked list of scored chunks.
        """
        vector_results = self.vector_store.search(query, top_k=top_k)

        if not use_hybrid:
            return vector_results

        bm25_results = self.bm25_store.search(query, top_k=top_k)

        fused = reciprocal_rank_fusion(
            [vector_results, bm25_results],
            k=self.rrf_k,
        )

        return fused[:top_k]
