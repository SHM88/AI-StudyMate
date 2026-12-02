"""PDF text extraction with page numbers and chunking."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import BinaryIO

from pypdf import PdfReader

import config


@dataclass
class PageText:
    page_number: int  # 1-based
    text: str


@dataclass
class TextChunk:
    chunk_id: int
    page_number: int
    text: str


class EmptyPDFError(ValueError):
    """Raised when a PDF has no extractable text."""


def extract_pages(source: str | bytes | BinaryIO) -> list[PageText]:
    """Extract text from each page of a PDF.

    Args:
        source: File path, raw bytes, or a binary file-like object.
    """
    if isinstance(source, bytes):
        reader = PdfReader(BytesIO(source))
    elif isinstance(source, str):
        reader = PdfReader(source)
    else:
        reader = PdfReader(source)

    pages: list[PageText] = []
    for index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        pages.append(PageText(page_number=index + 1, text=text))
    return pages


def pages_have_text(pages: list[PageText]) -> bool:
    return any(page.text for page in pages)


def chunk_pages(
    pages: list[PageText],
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[TextChunk]:
    """Split page text into overlapping character chunks, keeping page numbers."""
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = overlap if overlap is not None else config.CHUNK_OVERLAP
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    if not pages_have_text(pages):
        raise EmptyPDFError(
            "This PDF has no extractable text. "
            "Scanned/image-only PDFs need OCR, which is out of scope for this prototype."
        )

    chunks: list[TextChunk] = []
    chunk_id = 0
    step = chunk_size - overlap

    for page in pages:
        text = " ".join(page.text.split())
        if not text:
            continue

        if len(text) <= chunk_size:
            chunks.append(
                TextChunk(chunk_id=chunk_id, page_number=page.page_number, text=text)
            )
            chunk_id += 1
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        page_number=page.page_number,
                        text=piece,
                    )
                )
                chunk_id += 1
            if end >= len(text):
                break
            start += step

    if not chunks:
        raise EmptyPDFError(
            "This PDF has no extractable text. "
            "Scanned/image-only PDFs need OCR, which is out of scope for this prototype."
        )
    return chunks


def load_and_chunk(source: str | bytes | BinaryIO) -> tuple[list[PageText], list[TextChunk]]:
    """Convenience helper: extract pages then chunk them."""
    pages = extract_pages(source)
    chunks = chunk_pages(pages)
    return pages, chunks
