from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranking: bool = True
    use_hybrid: bool = True


class Citation(BaseModel):
    source_index: int
    source_file: str
    title: str
    page_number: int | None = None
    chunk_text: str
    relevance_score: float


class RetrievalMetadata(BaseModel):
    retrieval_method: str  # "hybrid" or "vector_only"
    reranking_applied: bool
    candidates_retrieved: int
    retrieval_time_ms: float
    generation_time_ms: float


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    uncited_claims: list[str]
    metadata: RetrievalMetadata


class IngestResponse(BaseModel):
    doc_count: int
    chunk_count: int
    vectors_upserted: int
    bm25_indexed: int
    duration_s: float


class DocumentInfo(BaseModel):
    source_file: str
    title: str
    chunk_count: int


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    doc_count: int
