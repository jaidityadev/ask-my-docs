"""Evaluation runner: executes full RAG pipeline against golden QA dataset.

Usage:
    python -m rag.evaluation.runner --golden eval/golden_qa.jsonl --output eval/reports/
    python -m rag.evaluation.runner --check-thresholds eval/reports/latest.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from sentence_transformers import CrossEncoder

from rag.config import settings
from rag.evaluation.dataset import load_golden_dataset
from rag.evaluation.metrics import (
    answer_relevance,
    citation_accuracy,
    faithfulness,
    retrieval_recall,
)

logger = logging.getLogger(__name__)


def run_evaluation(
    golden_path: Path,
    output_dir: Path,
) -> dict:
    """Run full evaluation suite against golden QA dataset.

    For each question:
    1. Retrieve chunks (hybrid)
    2. Rerank
    3. Generate answer
    4. Compute all 4 metrics

    Returns aggregated eval report.
    """
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer

    from rag.generation.llm import HFInferenceClient
    from rag.generation.prompts import build_prompt, extract_citations
    from rag.index.bm25_store import BM25Store
    from rag.index.vector_store import VectorStore
    from rag.retrieval.hybrid import HybridRetriever
    from rag.retrieval.reranker import CrossEncoderReranker

    # Load golden dataset
    golden_pairs = load_golden_dataset(golden_path)
    logger.info(f"Loaded {len(golden_pairs)} golden QA pairs")

    # Initialize pipeline components
    embedder = SentenceTransformer(settings.embedding_model)
    qdrant_client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)
    vector_store = VectorStore(qdrant_client, settings.qdrant_collection, embedder)

    bm25_store = BM25Store()
    if settings.bm25_index_path.exists():
        bm25_store.load(settings.bm25_index_path)

    hybrid_retriever = HybridRetriever(vector_store, bm25_store, rrf_k=settings.rrf_k)
    reranker = CrossEncoderReranker(settings.reranker_model)
    llm_client = HFInferenceClient(model=settings.llm_model, token=settings.hf_api_token or None)

    # Evaluation models
    relevance_model = CrossEncoder(settings.reranker_model)
    nli_model = CrossEncoder(settings.nli_model)

    # Run evaluation
    results = []
    aggregate = {
        "retrieval_recall": [],
        "answer_relevance": [],
        "faithfulness": [],
        "citation_precision": [],
        "citation_recall": [],
    }

    for i, golden in enumerate(golden_pairs):
        logger.info(f"Evaluating [{i + 1}/{len(golden_pairs)}]: {golden.question[:60]}...")

        # Retrieve
        candidates = hybrid_retriever.search(golden.question, top_k=settings.top_k_retrieval)
        chunks = reranker.rerank(golden.question, candidates, top_n=settings.top_k_rerank)

        # Generate
        prompt = build_prompt(golden.question, chunks)
        answer = llm_client.generate(prompt)

        # Compute metrics
        rr = retrieval_recall(candidates, golden)
        ar = answer_relevance(golden.question, answer, relevance_model)
        faith = faithfulness(answer, chunks, nli_model)
        cite = citation_accuracy(answer, chunks, nli_model)

        aggregate["retrieval_recall"].append(rr)
        aggregate["answer_relevance"].append(ar)
        aggregate["faithfulness"].append(faith)
        aggregate["citation_precision"].append(cite["precision"])
        aggregate["citation_recall"].append(cite["recall"])

        results.append(
            {
                "question": golden.question,
                "expected_answer": golden.expected_answer,
                "generated_answer": answer,
                "metrics": {
                    "retrieval_recall": round(rr, 4),
                    "answer_relevance": round(ar, 4),
                    "faithfulness": round(faith, 4),
                    "citation_precision": round(cite["precision"], 4),
                    "citation_recall": round(cite["recall"], 4),
                },
                "retrieved_sources": [c.source_file for c in chunks],
                "citations": extract_citations(answer, chunks),
            }
        )

    # Aggregate
    def _mean(vals: list[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "llm_model": settings.llm_model,
            "chunk_size": settings.chunk_size,
            "top_k_retrieval": settings.top_k_retrieval,
            "top_k_rerank": settings.top_k_rerank,
            "rrf_k": settings.rrf_k,
        },
        "aggregate_metrics": {
            "retrieval_recall": round(_mean(aggregate["retrieval_recall"]), 4),
            "answer_relevance": round(_mean(aggregate["answer_relevance"]), 4),
            "faithfulness": round(_mean(aggregate["faithfulness"]), 4),
            "citation_precision": round(_mean(aggregate["citation_precision"]), 4),
            "citation_recall": round(_mean(aggregate["citation_recall"]), 4),
        },
        "num_questions": len(golden_pairs),
        "details": results,
    }

    # Save report
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = output_dir / f"eval_{timestamp}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # Also save as latest.json for CI
    latest_path = output_dir / "latest.json"
    with open(latest_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Eval report saved to {report_path}")
    logger.info(f"Aggregate metrics: {report['aggregate_metrics']}")

    # Log to MLflow if available
    try:
        _log_to_mlflow(report)
    except Exception as e:
        logger.warning(f"MLflow logging skipped: {e}")

    return report


def _log_to_mlflow(report: dict) -> None:
    """Log evaluation results to MLflow."""
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("ask-my-docs-eval")

    with mlflow.start_run(run_name=f"eval_{report['timestamp']}"):
        mlflow.log_params(report["config"])
        mlflow.log_metrics(report["aggregate_metrics"])


def check_thresholds(report_path: Path) -> bool:
    """Check if eval metrics meet configured thresholds. Returns True if passing."""
    with open(report_path) as f:
        report = json.load(f)

    metrics = report["aggregate_metrics"]
    thresholds = {
        "retrieval_recall": settings.eval_retrieval_recall_threshold,
        "answer_relevance": settings.eval_relevance_threshold,
        "faithfulness": settings.eval_faithfulness_threshold,
        "citation_precision": settings.eval_citation_precision_threshold,
    }

    all_pass = True
    for metric, threshold in thresholds.items():
        value = metrics.get(metric, 0.0)
        status = "PASS" if value >= threshold else "FAIL"
        if status == "FAIL":
            all_pass = False
        logger.info(f"  {metric}: {value:.4f} (threshold: {threshold:.2f}) [{status}]")

    return all_pass


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    parser = argparse.ArgumentParser(description="RAG Evaluation Runner")
    parser.add_argument("--golden", type=Path, help="Path to golden QA JSONL file")
    parser.add_argument("--output", type=Path, help="Output directory for reports")
    parser.add_argument(
        "--check-thresholds", type=Path, help="Check thresholds against a report file"
    )
    args = parser.parse_args()

    if args.check_thresholds:
        passed = check_thresholds(args.check_thresholds)
        sys.exit(0 if passed else 1)

    if args.golden and args.output:
        run_evaluation(args.golden, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
