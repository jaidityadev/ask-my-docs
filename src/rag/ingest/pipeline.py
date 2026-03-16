"""Ingestion pipeline: load → chunk → embed → dual index (Qdrant + BM25)."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from rag.config import settings
from rag.index.bm25_store import BM25Store
from rag.index.vector_store import VectorStore
from rag.ingest.chunker import TokenAwareChunker
from rag.ingest.loader import load_directory

logger = logging.getLogger(__name__)


def run_ingestion(
    docs_dir: Path | None = None,
    qdrant_host: str | None = None,
    qdrant_port: int | None = None,
) -> dict:
    """Run the full ingestion pipeline.

    Returns:
        Dict with ingestion stats (doc_count, chunk_count, duration_s).
    """
    docs_dir = docs_dir or settings.docs_dir
    qdrant_host = qdrant_host or settings.qdrant_host
    qdrant_port = qdrant_port or settings.qdrant_port

    start = time.time()

    # 1. Load documents
    logger.info(f"Loading documents from {docs_dir}")
    documents = load_directory(docs_dir)
    logger.info(f"Loaded {len(documents)} pages/documents")

    if not documents:
        logger.warning("No documents found. Ensure docs/ directory has PDF/MD/TXT files.")
        return {"doc_count": 0, "chunk_count": 0, "duration_s": 0}

    # 2. Chunk
    chunker = TokenAwareChunker(
        tokenizer_name=settings.embedding_model,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = chunker.chunk_documents(documents)
    logger.info(
        f"Created {len(chunks)} chunks "
        f"(size={settings.chunk_size}, overlap={settings.chunk_overlap})"
    )

    # 3. Index into Qdrant (vector store)
    embedder = SentenceTransformer(settings.embedding_model)
    qdrant_client = QdrantClient(host=qdrant_host, port=qdrant_port)
    vector_store = VectorStore(qdrant_client, settings.qdrant_collection, embedder)
    vector_store.ensure_collection()
    upserted = vector_store.upsert(chunks)

    # 4. Build BM25 index
    bm25_store = BM25Store(index_path=settings.bm25_index_path)
    bm25_store.build(chunks)

    duration = time.time() - start
    stats = {
        "doc_count": len(documents),
        "chunk_count": len(chunks),
        "vectors_upserted": upserted,
        "bm25_indexed": bm25_store.count(),
        "duration_s": round(duration, 2),
    }

    logger.info(f"Ingestion complete: {stats}")
    return stats


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    stats = run_ingestion()
    print(f"\nIngestion stats: {stats}")
