from __future__ import annotations

from rag.index.vector_store import ScoredChunk
from rag.retrieval.hybrid import reciprocal_rank_fusion


def test_rrf_merges_two_lists():
    """RRF should merge results from two ranked lists and deduplicate."""
    list_a = [
        ScoredChunk("c1", "text1", 0.9, "a.pdf", "A", 1),
        ScoredChunk("c2", "text2", 0.8, "b.pdf", "B", 2),
        ScoredChunk("c3", "text3", 0.7, "c.pdf", "C", 3),
    ]
    list_b = [
        ScoredChunk("c2", "text2", 5.0, "b.pdf", "B", 2),
        ScoredChunk("c4", "text4", 4.0, "d.pdf", "D", 4),
        ScoredChunk("c1", "text1", 3.0, "a.pdf", "A", 1),
    ]

    fused = reciprocal_rank_fusion([list_a, list_b], k=60)

    # c1 and c2 appear in both lists, so they should rank higher
    chunk_ids = [c.chunk_id for c in fused]
    assert "c1" in chunk_ids
    assert "c2" in chunk_ids
    assert "c3" in chunk_ids
    assert "c4" in chunk_ids
    assert len(chunk_ids) == 4  # No duplicates

    # c2 is rank 0 in list_b and rank 1 in list_a → highest RRF
    # c1 is rank 0 in list_a and rank 2 in list_b → second highest
    assert fused[0].chunk_id == "c2"
    assert fused[1].chunk_id == "c1"


def test_rrf_single_list_preserves_order():
    """RRF with a single list should preserve the original ranking."""
    chunks = [
        ScoredChunk("c1", "text1", 0.9, "a.pdf", "A", 1),
        ScoredChunk("c2", "text2", 0.8, "b.pdf", "B", 2),
    ]
    fused = reciprocal_rank_fusion([chunks])
    assert fused[0].chunk_id == "c1"
    assert fused[1].chunk_id == "c2"


def test_rrf_empty_lists():
    """RRF should handle empty input gracefully."""
    fused = reciprocal_rank_fusion([])
    assert fused == []

    fused = reciprocal_rank_fusion([[], []])
    assert fused == []


def test_rrf_scores_are_positive():
    """All RRF scores should be positive."""
    chunks = [ScoredChunk("c1", "text", 0.5, "a.pdf", "A", 1)]
    fused = reciprocal_rank_fusion([chunks])
    assert all(c.score > 0 for c in fused)
