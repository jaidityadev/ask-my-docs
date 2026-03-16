from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import fitz  # pymupdf


@dataclass
class DocumentMetadata:
    source_file: str
    title: str
    page_number: int | None = None
    doc_id: str = ""

    def __post_init__(self):
        if not self.doc_id:
            self.doc_id = hashlib.sha256(self.source_file.encode()).hexdigest()[:16]


@dataclass
class Document:
    content: str
    metadata: DocumentMetadata
    chunk_id: str = ""
    chunk_index: int = 0

    def __post_init__(self):
        if not self.chunk_id:
            raw = f"{self.metadata.doc_id}:{self.chunk_index}"
            self.chunk_id = hashlib.sha256(raw.encode()).hexdigest()[:16]


class PDFLoader:
    """Extract text from PDF files with page-level metadata."""

    def load(self, path: Path) -> list[Document]:
        doc = fitz.open(str(path))
        title = doc.metadata.get("title", "") or path.stem
        documents = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text().strip()
            if not text:
                continue

            documents.append(
                Document(
                    content=text,
                    metadata=DocumentMetadata(
                        source_file=path.name,
                        title=title,
                        page_number=page_num + 1,
                    ),
                )
            )

        doc.close()
        return documents


class MarkdownLoader:
    """Load markdown files as single documents."""

    def load(self, path: Path) -> list[Document]:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return []

        return [
            Document(
                content=text,
                metadata=DocumentMetadata(
                    source_file=path.name,
                    title=path.stem,
                ),
            )
        ]


class TextLoader:
    """Load plain text files."""

    def load(self, path: Path) -> list[Document]:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return []

        return [
            Document(
                content=text,
                metadata=DocumentMetadata(
                    source_file=path.name,
                    title=path.stem,
                ),
            )
        ]


LOADERS = {
    ".pdf": PDFLoader(),
    ".md": MarkdownLoader(),
    ".txt": TextLoader(),
}


def load_directory(path: Path) -> list[Document]:
    """Load all supported documents from a directory."""
    documents = []
    for file_path in sorted(path.iterdir()):
        loader = LOADERS.get(file_path.suffix.lower())
        if loader:
            docs = loader.load(file_path)
            documents.extend(docs)
    return documents
