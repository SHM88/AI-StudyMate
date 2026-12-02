"""TF-IDF retrieval over document chunks."""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from modules.pdf_reader import TextChunk


@dataclass
class RetrievedChunk:
    chunk: TextChunk
    score: float


class DocumentRetriever:
    """Fit TF-IDF over chunks and retrieve the most relevant ones for a query."""

    def __init__(self, chunks: list[TextChunk]):
        if not chunks:
            raise ValueError("Cannot build a retriever with no chunks.")
        self.chunks = chunks
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_df=0.95,
            min_df=1,
        )
        texts = [c.text for c in chunks]
        self._matrix = self._vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        top_k = top_k or config.TOP_K_CHUNKS
        query = (query or "").strip()
        if not query:
            return []

        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).flatten()
        ranked = sorted(
            enumerate(scores),
            key=lambda item: item[1],
            reverse=True,
        )

        results: list[RetrievedChunk] = []
        for index, score in ranked[:top_k]:
            if score <= 0:
                continue
            results.append(
                RetrievedChunk(chunk=self.chunks[index], score=float(score))
            )
        return results

    def format_context(self, retrieved: list[RetrievedChunk]) -> str:
        if not retrieved:
            return ""
        blocks = []
        for item in retrieved:
            blocks.append(
                f"[Page {item.chunk.page_number}]\n{item.chunk.text}"
            )
        return "\n\n".join(blocks)

    def source_pages(self, retrieved: list[RetrievedChunk]) -> list[int]:
        pages = sorted({item.chunk.page_number for item in retrieved})
        return pages
