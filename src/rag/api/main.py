from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from rag.api.routes import configure, router
from rag.config import settings
from rag.generation.llm import HFInferenceClient
from rag.index.bm25_store import BM25Store
from rag.index.vector_store import VectorStore
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


def create_app(config=None) -> FastAPI:
    """Application factory for the Ask My Docs API."""
    cfg = config or settings

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        logger.info("Initializing models and stores...")

        # Embedding model
        embedder = SentenceTransformer(cfg.embedding_model)

        # Vector store
        qdrant_client = QdrantClient(host=cfg.qdrant_host, port=cfg.qdrant_port)
        vector_store = VectorStore(qdrant_client, cfg.qdrant_collection, embedder)
        vector_store.ensure_collection()

        # BM25 store
        bm25_store = BM25Store(index_path=cfg.bm25_index_path)
        if cfg.bm25_index_path.exists():
            bm25_store.load(cfg.bm25_index_path)
        else:
            logger.warning("BM25 index not found. Run /ingest to build it.")

        # Retrieval
        hybrid_retriever = HybridRetriever(vector_store, bm25_store, rrf_k=cfg.rrf_k)
        reranker = CrossEncoderReranker(cfg.reranker_model)

        # LLM
        llm_client = HFInferenceClient(model=cfg.llm_model, token=cfg.hf_api_token or None)

        # Inject into routes
        configure(vector_store, bm25_store, hybrid_retriever, reranker, llm_client)
        logger.info("All models loaded and ready.")

        yield

    app = FastAPI(
        title="Ask My Docs",
        description="Production RAG with hybrid retrieval and citations",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    return app


app = create_app()
