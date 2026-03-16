# Ask My Docs

Production RAG system with hybrid retrieval (BM25 + vector search), cross-encoder reranking, citation enforcement, and a CI-gated evaluation pipeline.

Built to query a corpus of ML/AI research papers with grounded, cited answers.

## Architecture

```
Documents (PDF/MD/TXT)
    │
    ▼
┌─────────────────────────────────────────────┐
│  INGEST PIPELINE                            │
│  PDF Loader → Token-Aware Chunker (512 tok) │
│       │                │                    │
│       ▼                ▼                    │
│  Qdrant (dense)   BM25 (sparse)            │
└─────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│  RETRIEVAL PIPELINE                         │
│  Hybrid Search (RRF Fusion)                 │
│       │                                     │
│       ▼                                     │
│  Cross-Encoder Reranker (top 20 → top 5)   │
└─────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│  GENERATION                                 │
│  Meta-Llama-3-8B (HF Inference API)        │
│  Citation-Enforced Prompt → [Source N]      │
└─────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────┐
│  EVALUATION (CI-Gated)                      │
│  Retrieval Recall · Answer Relevance        │
│  Faithfulness (NLI) · Citation Accuracy     │
│  MLflow Tracking · GitHub Actions Gate      │
└─────────────────────────────────────────────┘
```

## Key Features

- **Hybrid Retrieval** — BM25 sparse search + dense vector search fused with Reciprocal Rank Fusion (RRF). Most RAG systems only use vector search; hybrid catches keyword matches that embeddings miss.
- **Cross-Encoder Reranking** — Jointly scores query-document pairs for more accurate relevance ranking than bi-encoder similarity alone.
- **Citation Enforcement** — Every generated claim must reference `[Source N]`. Uncited claims are flagged in the API response.
- **NLI-Based Evaluation** — Faithfulness and citation accuracy measured via Natural Language Inference (not LLM-as-judge), making eval reproducible and cheap.
- **CI-Gated Quality** — GitHub Actions runs the full eval pipeline on every PR. Merges are blocked if metrics drop below thresholds.
- **A/B Toggle** — API flags (`use_hybrid`, `use_reranking`) let you demo the value of each component by toggling them off.

## Tech Stack

| Component | Technology |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB | Qdrant |
| Sparse Index | `rank-bm25` (BM25Okapi) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | Meta-Llama-3-8B-Instruct (HF Inference API) |
| Faithfulness | `cross-encoder/nli-deberta-v3-small` |
| API | FastAPI + Pydantic v2 |
| Experiment Tracking | MLflow |
| CI/CD | GitHub Actions |
| Containerization | Docker + Docker Compose |

## Quick Start

### Prerequisites

- Python 3.11+
- Docker (for Qdrant)
- [HuggingFace API token](https://huggingface.co/settings/tokens) (free)

### Setup

```bash
# Clone and install
git clone https://github.com/jaidityadev/ask-my-docs.git
cd ask-my-docs
python3 -m venv .venv && source .venv/bin/activate
make install

# Configure
cp .env.example .env
# Edit .env and add your HF_API_TOKEN

# Start Qdrant
docker-compose up -d qdrant

# Download paper corpus (15 landmark ML papers from arXiv)
make download-papers

# Ingest documents into both indexes
make ingest

# Start the API
make serve
```

The API is now running at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

### Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the key innovation in the Transformer architecture?"}'
```

Response includes the answer with `[Source N]` citations, structured citation metadata, retrieval timing, and any uncited claims flagged for transparency.

### Run Evaluation

```bash
make eval
```

Runs the full pipeline against 10 golden QA pairs and reports:
- **Retrieval Recall@K** — Are the right source documents retrieved?
- **Answer Relevance** — Does the answer address the question?
- **Faithfulness** — Are claims supported by the context? (NLI-based)
- **Citation Accuracy** — Do `[Source N]` references point to supporting text?

Results are logged to MLflow and saved to `eval/reports/`.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/query` | RAG query with citations |
| `POST` | `/ingest` | Trigger document ingestion |
| `GET` | `/documents` | List indexed documents |
| `GET` | `/health` | Service health check |

### Query Request Options

```json
{
  "question": "How does BERT differ from GPT?",
  "top_k": 5,
  "use_reranking": true,
  "use_hybrid": true
}
```

Set `use_hybrid: false` for vector-only search or `use_reranking: false` to skip cross-encoder — useful for demonstrating the value each component adds.

## Project Structure

```
src/rag/
├── ingest/          # Document loading, token-aware chunking, ingestion pipeline
├── index/           # Qdrant vector store, BM25 sparse index
├── retrieval/       # Hybrid search (RRF fusion), cross-encoder reranking
├── generation/      # LLM client, citation-enforced prompts
├── api/             # FastAPI endpoints, request/response models
└── evaluation/      # Metrics (retrieval recall, relevance, faithfulness, citation accuracy)
```

## Running Tests

```bash
make test    # 20 unit tests
make lint    # ruff linter
```

## Docker

Run the full stack (Qdrant + API + MLflow):

```bash
docker-compose up -d
```

| Service | Port |
|---|---|
| API | `localhost:8000` |
| Qdrant | `localhost:6333` |
| MLflow | `localhost:5000` |

## License

MIT
