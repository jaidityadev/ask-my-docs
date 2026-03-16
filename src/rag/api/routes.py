from __future__ import annotations

import logging
import time
from collections import defaultdict

from fastapi import APIRouter, HTTPException

from rag.api.models import (
    Citation,
    DocumentInfo,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RetrievalMetadata,
)
from rag.generation.prompts import build_prompt, extract_citations, find_uncited_claims
from rag.index.bm25_store import BM25Store
from rag.index.vector_store import VectorStore
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

router = APIRouter()

# These will be injected by the app factory
_vector_store: VectorStore | None = None
_bm25_store: BM25Store | None = None
_hybrid_retriever: HybridRetriever | None = None
_reranker: CrossEncoderReranker | None = None
_llm_client = None


def configure(
    vector_store: VectorStore,
    bm25_store: BM25Store,
    hybrid_retriever: HybridRetriever,
    reranker: CrossEncoderReranker,
    llm_client,
) -> None:
    """Inject dependencies into routes."""
    global _vector_store, _bm25_store, _hybrid_retriever, _reranker, _llm_client
    _vector_store = vector_store
    _bm25_store = bm25_store
    _hybrid_retriever = hybrid_retriever
    _reranker = reranker
    _llm_client = llm_client


@router.get("/health", response_model=HealthResponse)
async def health():
    doc_count = _vector_store.count() if _vector_store else 0
    return HealthResponse(
        status="ok",
        models_loaded=_reranker is not None and _llm_client is not None,
        doc_count=doc_count,
    )


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    if not _hybrid_retriever or not _llm_client:
        raise HTTPException(status_code=503, detail="Service not initialized. Run /ingest first.")

    # 1. Retrieve
    retrieval_start = time.time()
    candidates = _hybrid_retriever.search(
        query=request.question,
        top_k=request.top_k * 4,  # Retrieve more for reranking
        use_hybrid=request.use_hybrid,
    )
    retrieval_method = "hybrid" if request.use_hybrid else "vector_only"
    candidates_count = len(candidates)

    # 2. Rerank
    if request.use_reranking and _reranker and candidates:
        chunks = _reranker.rerank(request.question, candidates, top_n=request.top_k)
    else:
        chunks = candidates[: request.top_k]

    retrieval_time = (time.time() - retrieval_start) * 1000

    # 3. Generate
    gen_start = time.time()
    prompt = build_prompt(request.question, chunks)
    answer = _llm_client.generate(prompt)
    gen_time = (time.time() - gen_start) * 1000

    # 4. Extract citations
    raw_citations = extract_citations(answer, chunks)
    citations = [Citation(**c) for c in raw_citations]
    uncited = find_uncited_claims(answer)

    return QueryResponse(
        answer=answer,
        citations=citations,
        uncited_claims=uncited,
        metadata=RetrievalMetadata(
            retrieval_method=retrieval_method,
            reranking_applied=request.use_reranking,
            candidates_retrieved=candidates_count,
            retrieval_time_ms=round(retrieval_time, 2),
            generation_time_ms=round(gen_time, 2),
        ),
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest():
    from rag.ingest.pipeline import run_ingestion

    stats = run_ingestion()
    return IngestResponse(**stats)


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents():
    if not _vector_store:
        return []

    # Scroll through all points to collect document info
    all_points, _ = _vector_store.client.scroll(
        collection_name=_vector_store.collection,
        limit=10000,
        with_payload=True,
        with_vectors=False,
    )

    doc_chunks: dict[str, dict] = defaultdict(lambda: {"title": "", "count": 0})
    for point in all_points:
        source = point.payload["source_file"]
        doc_chunks[source]["title"] = point.payload["title"]
        doc_chunks[source]["count"] += 1

    return [
        DocumentInfo(source_file=src, title=info["title"], chunk_count=info["count"])
        for src, info in sorted(doc_chunks.items())
    ]
