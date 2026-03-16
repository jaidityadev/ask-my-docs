from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GoldenQA:
    question: str
    expected_answer: str
    source_docs: list[str]  # Expected source filenames
    source_pages: list[int] | None = None


def load_golden_dataset(path: Path) -> list[GoldenQA]:
    """Load golden QA pairs from a JSONL file."""
    pairs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            pairs.append(
                GoldenQA(
                    question=data["question"],
                    expected_answer=data["expected_answer"],
                    source_docs=data.get("source_docs", []),
                    source_pages=data.get("source_pages"),
                )
            )
    return pairs
