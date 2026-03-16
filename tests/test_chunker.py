from __future__ import annotations

import pytest

from rag.ingest.chunker import TokenAwareChunker
from rag.ingest.loader import Document, DocumentMetadata


@pytest.fixture
def chunker():
    return TokenAwareChunker(chunk_size=50, chunk_overlap=10)


@pytest.fixture
def long_document():
    """Document long enough to require multiple chunks."""
    text = " ".join(
        [
            "The Transformer architecture revolutionized natural language processing.",
            "Self-attention mechanisms allow parallel processing of sequences.",
            "Multi-head attention provides multiple representation subspaces.",
            "Positional encodings inject sequence order information.",
            "The encoder-decoder structure enables sequence-to-sequence tasks.",
            "Layer normalization and residual connections stabilize training.",
            "The feedforward network applies non-linear transformations.",
            "Scaled dot-product attention prevents gradient issues.",
            "Training uses label smoothing and learning rate warmup.",
            "The model achieves state-of-the-art results on translation benchmarks.",
        ]
    )
    return Document(
        content=text,
        metadata=DocumentMetadata(
            source_file="test.pdf",
            title="Test Paper",
            page_number=1,
        ),
    )


def test_short_text_single_chunk(chunker):
    doc = Document(
        content="Short text.",
        metadata=DocumentMetadata(source_file="test.pdf", title="Test"),
    )
    chunks = chunker.chunk(doc)
    assert len(chunks) == 1
    assert chunks[0].content == "Short text."


def test_long_text_produces_multiple_chunks(chunker, long_document):
    chunks = chunker.chunk(long_document)
    assert len(chunks) > 1


def test_chunks_preserve_metadata(chunker, long_document):
    chunks = chunker.chunk(long_document)
    for chunk in chunks:
        assert chunk.metadata.source_file == "test.pdf"
        assert chunk.metadata.title == "Test Paper"
        assert chunk.metadata.page_number == 1


def test_chunk_ids_are_unique(chunker, long_document):
    chunks = chunker.chunk(long_document)
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))


def test_empty_document_returns_empty(chunker):
    doc = Document(
        content="",
        metadata=DocumentMetadata(source_file="test.pdf", title="Test"),
    )
    chunks = chunker.chunk(doc)
    assert len(chunks) == 0


def test_chunk_documents_batch(chunker, sample_documents):
    chunks = chunker.chunk_documents(sample_documents)
    assert len(chunks) >= len(sample_documents)
    # Each chunk should have valid content
    for chunk in chunks:
        assert chunk.content.strip()
