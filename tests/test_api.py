from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rag.api.main import create_app
from rag.api.routes import configure
from rag.generation.llm import MockLLMClient
from rag.index.vector_store import ScoredChunk


class MockVectorStore:
    def __init__(self):
        self.collection = "test"

    def count(self):
        return 10

    def search(self, query, top_k=20):
        return [
            ScoredChunk("c1", "Test content about transformers.", 0.9, "test.pdf", "Test", 1),
        ]

    def ensure_collection(self):
        pass

    @property
    def client(self):
        return self


class MockBM25Store:
    def search(self, query, top_k=20):
        return [
            ScoredChunk("c1", "Test content about transformers.", 3.5, "test.pdf", "Test", 1),
        ]

    def count(self):
        return 10


class MockReranker:
    def rerank(self, query, chunks, top_n=5):
        return chunks[:top_n]


class MockHybridRetriever:
    def __init__(self, vs, bm25, rrf_k=60):
        self.vector_store = vs
        self.bm25_store = bm25

    def search(self, query, top_k=20, use_hybrid=True):
        return [
            ScoredChunk("c1", "Test content about transformers.", 0.9, "test.pdf", "Test", 1),
        ]


@pytest.fixture
def client():
    app = create_app.__wrapped__() if hasattr(create_app, "__wrapped__") else create_app.__code__
    # Create app without startup event
    from fastapi import FastAPI

    app = FastAPI(title="Test")
    from rag.api.routes import router

    app.include_router(router)

    # Configure with mocks
    vs = MockVectorStore()
    bm25 = MockBM25Store()
    configure(
        vector_store=vs,
        bm25_store=bm25,
        hybrid_retriever=MockHybridRetriever(vs, bm25),
        reranker=MockReranker(),
        llm_client=MockLLMClient(
            "Self-attention enables parallel processing [Source 1]."
        ),
    )

    return TestClient(app)


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["models_loaded"] is True


def test_query_endpoint(client):
    response = client.post("/query", json={"question": "What is self-attention?"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "citations" in data
    assert "metadata" in data
    assert len(data["citations"]) > 0


def test_query_with_options(client):
    response = client.post(
        "/query",
        json={
            "question": "What is BERT?",
            "top_k": 3,
            "use_reranking": False,
            "use_hybrid": False,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["metadata"]["reranking_applied"] is False
    assert data["metadata"]["retrieval_method"] == "vector_only"


def test_query_validation(client):
    response = client.post("/query", json={"question": ""})
    assert response.status_code == 422
