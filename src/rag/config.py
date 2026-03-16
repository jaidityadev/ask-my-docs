from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    # Paths
    docs_dir: Path = Path("docs/arxiv")
    eval_golden_path: Path = Path("eval/golden_qa.jsonl")
    eval_reports_dir: Path = Path("eval/reports")
    bm25_index_path: Path = Path("bm25_index.pkl")

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "ask_my_docs"

    # Models
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"

    # HuggingFace
    hf_api_token: str = ""

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64

    # Retrieval
    top_k_retrieval: int = 20
    top_k_rerank: int = 5
    rrf_k: int = 60

    # Evaluation thresholds
    eval_retrieval_recall_threshold: float = 0.70
    eval_relevance_threshold: float = 0.65
    eval_faithfulness_threshold: float = 0.60
    eval_citation_precision_threshold: float = 0.60

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"


settings = Settings()
