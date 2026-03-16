"""Semi-automated golden QA generation from document chunks.

Generates candidate Q&A pairs from your corpus using an LLM,
which you then manually curate into eval/golden_qa.jsonl.

Usage:
    python scripts/generate_golden_qa.py --docs-dir docs/arxiv --output eval/candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from huggingface_hub import InferenceClient

from rag.config import settings
from rag.ingest.chunker import TokenAwareChunker
from rag.ingest.loader import load_directory

logger = logging.getLogger(__name__)

QA_GEN_PROMPT = """Given the following text from a research paper, generate 3 factual questions that can be answered ONLY using this text. For each question, provide:
1. The question
2. A concise answer (1-2 sentences)
3. The key phrase from the text that supports the answer

Text:
{chunk_text}

Source: {source_file}, Page: {page_number}

Output as JSON array:
[{{"question": "...", "answer": "...", "supporting_text": "..."}}]"""


def generate_candidates(
    docs_dir: Path,
    output_path: Path,
    max_chunks: int = 30,
) -> None:
    # Load and chunk documents
    documents = load_directory(docs_dir)
    chunker = TokenAwareChunker(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    chunks = chunker.chunk_documents(documents)

    # Sample chunks (take every Nth to get variety across documents)
    step = max(1, len(chunks) // max_chunks)
    sampled = chunks[::step][:max_chunks]

    logger.info(f"Generating QA pairs from {len(sampled)} chunks...")

    client = InferenceClient(model=settings.llm_model, token=settings.hf_api_token or None)

    candidates = []
    for i, chunk in enumerate(sampled):
        prompt = QA_GEN_PROMPT.format(
            chunk_text=chunk.content[:1500],
            source_file=chunk.metadata.source_file,
            page_number=chunk.metadata.page_number or "N/A",
        )

        try:
            response = client.text_generation(prompt, max_new_tokens=500, temperature=0.3)
            # Try to parse JSON from response
            pairs = json.loads(response.strip())
            for pair in pairs:
                candidates.append(
                    {
                        "question": pair["question"],
                        "expected_answer": pair["answer"],
                        "source_docs": [chunk.metadata.source_file],
                        "source_pages": [chunk.metadata.page_number] if chunk.metadata.page_number else [],
                    }
                )
            logger.info(f"  [{i + 1}/{len(sampled)}] Generated {len(pairs)} pairs from {chunk.metadata.source_file}")
        except Exception as e:
            logger.warning(f"  [{i + 1}/{len(sampled)}] Failed: {e}")

    # Save candidates
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for candidate in candidates:
            f.write(json.dumps(candidate) + "\n")

    logger.info(f"Saved {len(candidates)} candidate QA pairs to {output_path}")
    logger.info("Review and curate these into eval/golden_qa.jsonl")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs-dir", type=Path, default=Path("docs/arxiv"))
    parser.add_argument("--output", type=Path, default=Path("eval/candidates.jsonl"))
    parser.add_argument("--max-chunks", type=int, default=30)
    args = parser.parse_args()
    generate_candidates(args.docs_dir, args.output, args.max_chunks)
