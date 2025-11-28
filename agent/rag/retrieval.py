import re
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    """Small text chunk taken from one markdown file."""
    id: str
    content: str
    source: str
    score: float = 0.0


class TFIDFRetriever:
    """Simple TF-IDF based retriever."""

    def __init__(self, docs_dir: str | Path):
        self.docs_dir = Path(docs_dir)
        self.chunks: list[Chunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None

        self._load_documents()
        self._build_index()

    def _load_documents(self) -> None:
        """Read markdown files and create chunks."""
        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Docs directory not found: {self.docs_dir}")

        for doc_path in self.docs_dir.glob("*.md"):
            content = doc_path.read_text(encoding="utf-8")
            source = doc_path.stem
            chunks = self._chunk_document(content, source)
            self.chunks.extend(chunks)

    def _chunk_document(self, content: str, source: str) -> list[Chunk]:
        """Split document by headers and paragraphs."""
        chunks: list[Chunk] = []

        sections = re.split(r"\n(?=##?\s)", content)

        for section in sections:
            section = section.strip()
            if not section:
                continue

            paragraphs = self._split_into_paragraphs(section)

            for para in paragraphs:
                para = para.strip()
                if len(para) < 10:
                    continue

                chunk_id = f"{source}::chunk{len(chunks)}"
                chunks.append(
                    Chunk(
                        id=chunk_id,
                        content=para,
                        source=source,
                    )
                )

        return chunks

    def _split_into_paragraphs(self, text: str, max_length: int = 500) -> list[str]:
        """Split into paragraphs with a simple max length."""
        parts = re.split(r"\n\n+", text)

        paragraphs: list[str] = []
        current = ""

        for part in parts:
            part = part.strip()
            if not part:
                continue

            if len(current) + len(part) < max_length:
                current = f"{current}\n\n{part}" if current else part
            else:
                if current:
                    paragraphs.append(current)
                current = part

        if current:
            paragraphs.append(current)

        return paragraphs

    def _build_index(self) -> None:
        """Build TF-IDF matrix once."""
        if not self.chunks:
            return

        texts = [chunk.content for chunk in self.chunks]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 3) -> list[Chunk]:
        """Return top_k chunks most similar to the query."""
        if not self.chunks or self.vectorizer is None:
            return []

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix)[0]

        top_indices = np.argsort(similarities)[::-1][:top_k]

        results: list[Chunk] = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score <= 0.0:
                continue

            chunk = self.chunks[idx]
            results.append(
                Chunk(
                    id=chunk.id,
                    content=chunk.content,
                    source=chunk.source,
                    score=score,
                )
            )

        return results

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        """Find one chunk by its ID."""
        for chunk in self.chunks:
            if chunk.id == chunk_id:
                return chunk
        return None

    def get_all_chunks(self) -> list[Chunk]:
        """Return a shallow copy of all chunks."""
        return list(self.chunks)

    def get_chunks_by_source(self, source: str) -> list[Chunk]:
        """Return all chunks that came from one source file."""
        return [c for c in self.chunks if c.source == source]
