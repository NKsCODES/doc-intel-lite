"""Split pages into overlapping chunks that keep their source and page for citations."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .ocr import Page


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int
    text: str


_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def chunk_pages(pages: list[Page], max_words: int = 120, overlap_words: int = 20) -> list[Chunk]:
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")
    chunks: list[Chunk] = []
    for page in pages:
        sentences = [s.strip() for s in _SENTENCE.split(" ".join(page.text.split())) if s.strip()]
        current: list[str] = []
        for sentence in sentences:
            words = sentence.split()
            if current and len(current) + len(words) > max_words:
                chunks.append(_make(page, len(chunks), current))
                current = current[-overlap_words:]
            current.extend(words)
        if current:
            chunks.append(_make(page, len(chunks), current))
    return chunks


def _make(page: Page, index: int, words: list[str]) -> Chunk:
    return Chunk(id=f"c{index}", source=page.source, page=page.page, text=" ".join(words))
