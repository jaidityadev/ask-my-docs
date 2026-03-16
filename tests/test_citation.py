from __future__ import annotations

from rag.generation.prompts import (
    build_prompt,
    extract_citations,
    find_uncited_claims,
    format_sources,
)
from rag.index.vector_store import ScoredChunk


def _make_chunks() -> list[ScoredChunk]:
    return [
        ScoredChunk("c1", "Transformers use self-attention.", 0.9, "attn.pdf", "Attention", 1),
        ScoredChunk("c2", "BERT uses masked LM.", 0.8, "bert.pdf", "BERT", 2),
    ]


def test_format_sources():
    chunks = _make_chunks()
    formatted = format_sources(chunks)
    assert "[Source 1]" in formatted
    assert "[Source 2]" in formatted
    assert "Attention" in formatted
    assert "BERT" in formatted


def test_build_prompt_contains_question():
    chunks = _make_chunks()
    prompt = build_prompt("What is attention?", chunks)
    assert "What is attention?" in prompt
    assert "[Source 1]" in prompt
    assert "RULES:" in prompt


def test_extract_citations():
    chunks = _make_chunks()
    answer = "Self-attention is key [Source 1]. BERT is bidirectional [Source 2]."
    citations = extract_citations(answer, chunks)
    assert len(citations) == 2
    assert citations[0]["source_file"] == "attn.pdf"
    assert citations[1]["source_file"] == "bert.pdf"


def test_extract_citations_invalid_index():
    chunks = _make_chunks()
    answer = "Something [Source 5]."
    citations = extract_citations(answer, chunks)
    assert len(citations) == 0  # Source 5 doesn't exist


def test_find_uncited_claims():
    answer = (
        "Self-attention is the core mechanism [Source 1]. "
        "BERT uses masked language modeling for pre-training. "
        "The model achieves state of the art results [Source 2]."
    )
    uncited = find_uncited_claims(answer)
    assert any("BERT" in claim for claim in uncited)


def test_find_uncited_claims_all_cited():
    answer = "Transformers use attention [Source 1]. BERT is bidirectional [Source 2]."
    uncited = find_uncited_claims(answer)
    assert len(uncited) == 0
