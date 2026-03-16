from __future__ import annotations

import re

from rag.index.vector_store import ScoredChunk

SYSTEM_PROMPT = """You are a research assistant. Answer the question using ONLY the provided sources.

RULES:
1. Every factual claim MUST include a citation in the format [Source N].
2. If no source supports a claim, do not make it.
3. At the end of your answer, list all sources you cited with their titles.
4. If the sources are insufficient to answer, say "I don't have enough information to answer this fully" and cite what you can.
5. Be concise and direct."""

QA_TEMPLATE = """{system_prompt}

SOURCES:
{sources}

QUESTION: {question}

ANSWER (with citations):"""


def format_sources(chunks: list[ScoredChunk]) -> str:
    """Format retrieved chunks as numbered sources for the prompt."""
    sources = []
    for i, chunk in enumerate(chunks, 1):
        page_info = f", Page {chunk.page_number}" if chunk.page_number else ""
        sources.append(f"[Source {i}] Title: {chunk.title}{page_info}\n{chunk.text}")
    return "\n\n".join(sources)


def build_prompt(question: str, chunks: list[ScoredChunk]) -> str:
    """Build the full citation-enforced prompt."""
    return QA_TEMPLATE.format(
        system_prompt=SYSTEM_PROMPT,
        sources=format_sources(chunks),
        question=question,
    )


def extract_citations(answer: str, chunks: list[ScoredChunk]) -> list[dict]:
    """Parse [Source N] references from the answer and map to chunk metadata."""
    pattern = r"\[Source\s+(\d+)\]"
    cited_indices = set(int(m) for m in re.findall(pattern, answer))

    citations = []
    for idx in sorted(cited_indices):
        if 1 <= idx <= len(chunks):
            chunk = chunks[idx - 1]
            citations.append(
                {
                    "source_index": idx,
                    "source_file": chunk.source_file,
                    "title": chunk.title,
                    "page_number": chunk.page_number,
                    "chunk_text": chunk.text[:300],
                    "relevance_score": chunk.score,
                }
            )

    return citations


def find_uncited_claims(answer: str) -> list[str]:
    """Identify sentences in the answer that don't contain citations."""
    # Split answer into sentences (excluding the source list at the end)
    # Stop at "Sources:" or similar section headers
    main_answer = re.split(r"\n\s*(?:Sources|References):", answer, flags=re.IGNORECASE)[0]
    sentences = re.split(r"(?<=[.!?])\s+", main_answer.strip())

    uncited = []
    citation_pattern = r"\[Source\s+\d+\]"

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        # Skip very short sentences (transitions, hedging)
        if len(sentence.split()) < 5:
            continue
        if not re.search(citation_pattern, sentence):
            uncited.append(sentence)

    return uncited
