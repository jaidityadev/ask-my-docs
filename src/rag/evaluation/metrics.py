"""Evaluation metrics for RAG pipeline quality.

Four metrics, each returning 0.0-1.0:
1. Retrieval Recall@K — do retrieved chunks contain the expected source documents?
2. Answer Relevance — does the answer address the question? (cross-encoder score)
3. Faithfulness — are answer claims supported by the context? (NLI-based)
4. Citation Accuracy — are [Source N] references correct? (NLI-based)
"""

from __future__ import annotations

import re

from sentence_transformers import CrossEncoder

from rag.evaluation.dataset import GoldenQA
from rag.index.vector_store import ScoredChunk


def retrieval_recall(
    retrieved_chunks: list[ScoredChunk],
    golden: GoldenQA,
) -> float:
    """Fraction of expected source docs that appear in retrieved chunks."""
    if not golden.source_docs:
        return 1.0

    retrieved_sources = {c.source_file for c in retrieved_chunks}
    hits = sum(1 for doc in golden.source_docs if doc in retrieved_sources)
    return hits / len(golden.source_docs)


def answer_relevance(
    question: str,
    answer: str,
    relevance_model: CrossEncoder,
) -> float:
    """Score how well the answer addresses the question using a cross-encoder.

    Returns a normalized 0-1 score (sigmoid of raw cross-encoder score).
    """
    import math

    raw_score = float(relevance_model.predict([(question, answer)])[0])
    # Sigmoid normalization to 0-1 range
    return 1.0 / (1.0 + math.exp(-raw_score))


def faithfulness(
    answer: str,
    context_chunks: list[ScoredChunk],
    nli_model: CrossEncoder,
) -> float:
    """Check if answer claims are entailed by the retrieved context.

    Uses NLI (Natural Language Inference) model to check entailment
    of each answer sentence against the concatenated context.
    This is more rigorous than LLM-as-judge approaches.

    Returns fraction of answer sentences that are entailed by context.
    """
    # Split answer into sentences
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    sentences = [s.strip() for s in sentences if len(s.split()) >= 5]

    if not sentences:
        return 1.0

    # Concatenate context (truncate to avoid excessive length)
    context = " ".join(c.text for c in context_chunks)[:3000]

    entailed_count = 0
    for sentence in sentences:
        # NLI models output [contradiction, neutral, entailment] logits
        scores = nli_model.predict([(context, sentence)])
        # For cross-encoder/nli-deberta-v3-small: scores are [contra, neutral, entail]
        if hasattr(scores[0], "__len__"):
            # Multi-class output: entailment is index 2 (or last)
            entailed_count += 1 if scores[0][-1] > scores[0][0] else 0
        else:
            # Single score output
            entailed_count += 1 if float(scores[0]) > 0.5 else 0

    return entailed_count / len(sentences)


def citation_accuracy(
    answer: str,
    context_chunks: list[ScoredChunk],
    nli_model: CrossEncoder,
) -> dict[str, float]:
    """Verify that [Source N] citations actually support their claims.

    Returns:
        Dict with 'precision' (fraction of citations that are correct)
        and 'recall' (fraction of factual sentences that have citations).
    """
    citation_pattern = r"\[Source\s+(\d+)\]"

    # Find all sentences with citations
    main_answer = re.split(r"\n\s*(?:Sources|References):", answer, flags=re.IGNORECASE)[0]
    sentences = re.split(r"(?<=[.!?])\s+", main_answer.strip())

    cited_correct = 0
    cited_total = 0
    factual_sentences = 0
    cited_sentences = 0

    for sentence in sentences:
        if len(sentence.split()) < 5:
            continue
        factual_sentences += 1

        refs = re.findall(citation_pattern, sentence)
        if refs:
            cited_sentences += 1

        for ref in refs:
            idx = int(ref)
            cited_total += 1
            if 1 <= idx <= len(context_chunks):
                source_text = context_chunks[idx - 1].text
                # Check if the source actually supports this sentence
                clean_sentence = re.sub(citation_pattern, "", sentence).strip()
                scores = nli_model.predict([(source_text, clean_sentence)])
                if hasattr(scores[0], "__len__"):
                    is_supported = scores[0][-1] > scores[0][0]
                else:
                    is_supported = float(scores[0]) > 0.5
                if is_supported:
                    cited_correct += 1

    precision = cited_correct / cited_total if cited_total > 0 else 0.0
    recall = cited_sentences / factual_sentences if factual_sentences > 0 else 0.0

    return {"precision": precision, "recall": recall}
