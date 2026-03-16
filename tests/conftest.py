from __future__ import annotations

import pytest

from rag.index.vector_store import ScoredChunk
from rag.ingest.loader import Document, DocumentMetadata


@pytest.fixture
def sample_documents() -> list[Document]:
    """Create sample documents for testing."""
    return [
        Document(
            content="The Transformer model relies entirely on self-attention mechanisms. "
            "It dispenses with recurrence and convolutions entirely. "
            "The architecture consists of an encoder and decoder, "
            "each composed of stacked layers. "
            "Multi-head attention allows the model to attend to "
            "different positions simultaneously.",
            metadata=DocumentMetadata(
                source_file="attention.pdf",
                title="Attention Is All You Need",
                page_number=1,
            ),
        ),
        Document(
            content="BERT is designed to pre-train deep bidirectional representations. "
            "Unlike previous models, BERT jointly conditions on both left and right context. "
            "The masked language model objective randomly masks tokens for prediction. "
            "Fine-tuning BERT requires adding just one output layer for downstream tasks.",
            metadata=DocumentMetadata(
                source_file="bert.pdf",
                title="BERT: Pre-training of Deep Bidirectional Transformers",
                page_number=1,
            ),
        ),
    ]


@pytest.fixture
def sample_chunks() -> list[ScoredChunk]:
    """Create sample scored chunks for retrieval testing."""
    return [
        ScoredChunk(
            chunk_id="chunk_001",
            text="The Transformer uses self-attention to process sequences in parallel.",
            score=0.95,
            source_file="attention.pdf",
            title="Attention Is All You Need",
            page_number=1,
        ),
        ScoredChunk(
            chunk_id="chunk_002",
            text="BERT uses masked language modeling for bidirectional pre-training.",
            score=0.88,
            source_file="bert.pdf",
            title="BERT",
            page_number=2,
        ),
        ScoredChunk(
            chunk_id="chunk_003",
            text="RAG combines retrieval with generation for knowledge-grounded responses.",
            score=0.82,
            source_file="rag.pdf",
            title="Retrieval-Augmented Generation",
            page_number=1,
        ),
    ]
