from __future__ import annotations

import hashlib
import re

from tokenizers import Tokenizer

from rag.ingest.loader import Document, DocumentMetadata


class TokenAwareChunker:
    """Recursive character splitter that respects token boundaries.

    Splits text using a hierarchy: paragraphs → sentences → words,
    measuring chunk size in tokens (aligned with embedding model context window).
    """

    def __init__(
        self,
        tokenizer_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ):
        self.tokenizer = Tokenizer.from_pretrained(tokenizer_name)
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _token_length(self, text: str) -> int:
        encoding = self.tokenizer.encode(text, add_special_tokens=False)
        return len(encoding.ids)

    def _split_into_sentences(self, text: str) -> list[str]:
        """Split text into sentences, preserving paragraph structure."""
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def chunk(self, document: Document) -> list[Document]:
        """Split a document into token-aware chunks with overlap."""
        text = document.content
        if not text.strip():
            return []

        if self._token_length(text) <= self.chunk_size:
            return [
                Document(
                    content=text,
                    metadata=document.metadata,
                    chunk_index=0,
                )
            ]

        sentences = self._split_into_sentences(text)
        chunks: list[Document] = []
        current_sentences: list[str] = []
        current_tokens = 0
        chunk_idx = 0

        for sentence in sentences:
            sentence_tokens = self._token_length(sentence)

            # If a single sentence exceeds chunk_size, split by words
            if sentence_tokens > self.chunk_size:
                # Flush current buffer first
                if current_sentences:
                    chunk_text = " ".join(current_sentences)
                    chunks.append(self._make_chunk(chunk_text, document, chunk_idx))
                    chunk_idx += 1
                    current_sentences = self._get_overlap_sentences(
                        current_sentences, self.chunk_overlap
                    )
                    current_tokens = self._token_length(" ".join(current_sentences))

                # Split long sentence by words
                word_chunks = self._split_long_text(sentence)
                for wc in word_chunks:
                    chunks.append(self._make_chunk(wc, document, chunk_idx))
                    chunk_idx += 1
                continue

            if current_tokens + sentence_tokens > self.chunk_size and current_sentences:
                chunk_text = " ".join(current_sentences)
                chunks.append(self._make_chunk(chunk_text, document, chunk_idx))
                chunk_idx += 1

                # Keep overlap sentences
                current_sentences = self._get_overlap_sentences(
                    current_sentences, self.chunk_overlap
                )
                current_tokens = self._token_length(" ".join(current_sentences))

            current_sentences.append(sentence)
            current_tokens += sentence_tokens

        # Flush remaining
        if current_sentences:
            chunk_text = " ".join(current_sentences)
            chunks.append(self._make_chunk(chunk_text, document, chunk_idx))

        return chunks

    def _make_chunk(self, text: str, source_doc: Document, chunk_index: int) -> Document:
        chunk_id = hashlib.sha256(
            f"{source_doc.metadata.doc_id}:{chunk_index}".encode()
        ).hexdigest()[:16]
        return Document(
            content=text,
            metadata=DocumentMetadata(
                source_file=source_doc.metadata.source_file,
                title=source_doc.metadata.title,
                page_number=source_doc.metadata.page_number,
                doc_id=source_doc.metadata.doc_id,
            ),
            chunk_id=chunk_id,
            chunk_index=chunk_index,
        )

    def _get_overlap_sentences(self, sentences: list[str], overlap_tokens: int) -> list[str]:
        """Return trailing sentences that fit within the overlap token budget."""
        overlap: list[str] = []
        token_count = 0
        for sentence in reversed(sentences):
            token_count += self._token_length(sentence)
            if token_count > overlap_tokens:
                break
            overlap.insert(0, sentence)
        return overlap

    def _split_long_text(self, text: str) -> list[str]:
        """Split text that exceeds chunk_size by words."""
        words = text.split()
        chunks = []
        current_words: list[str] = []
        current_tokens = 0

        for word in words:
            word_tokens = self._token_length(word)
            if current_tokens + word_tokens > self.chunk_size and current_words:
                chunks.append(" ".join(current_words))
                current_words = []
                current_tokens = 0
            current_words.append(word)
            current_tokens += word_tokens

        if current_words:
            chunks.append(" ".join(current_words))

        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """Chunk a list of documents, re-indexing chunks sequentially."""
        all_chunks = []
        for doc in documents:
            chunks = self.chunk(doc)
            all_chunks.extend(chunks)
        return all_chunks
