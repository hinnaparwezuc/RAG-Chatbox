"""Text chunking.

Splits on the largest natural boundary that fits the budget — paragraphs first,
then sentences, then a hard character split as a last resort — so a chunk rarely
cuts a sentence in half. Overlap carries the tail of one chunk into the next so
a fact that straddles a boundary is still retrievable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_PARAGRAPH_RE = re.compile(r"\n\s*\n")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE_RE = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class TextChunk:
    text: str
    index: int


def normalize(text: str) -> str:
    """Collapse runs of spaces/tabs and trim trailing whitespace per line."""
    lines = [_WHITESPACE_RE.sub(" ", line).rstrip() for line in text.splitlines()]
    collapsed = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", collapsed).strip()


def _split_long(piece: str, chunk_size: int) -> list[str]:
    """Break a piece that is itself longer than chunk_size into sentences/slices."""
    if len(piece) <= chunk_size:
        return [piece]

    out: list[str] = []
    buffer = ""
    for sentence in _SENTENCE_RE.split(piece):
        if not sentence:
            continue
        if len(sentence) > chunk_size:
            if buffer:
                out.append(buffer)
                buffer = ""
            for start in range(0, len(sentence), chunk_size):
                out.append(sentence[start : start + chunk_size])
            continue
        candidate = f"{buffer} {sentence}".strip() if buffer else sentence
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            out.append(buffer)
            buffer = sentence
    if buffer:
        out.append(buffer)
    return out


def chunk_text(text: str, chunk_size: int = 900, chunk_overlap: int = 150) -> list[TextChunk]:
    """Split ``text`` into overlapping chunks of at most ``chunk_size`` characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    cleaned = normalize(text)
    if not cleaned:
        return []

    pieces: list[str] = []
    for paragraph in _PARAGRAPH_RE.split(cleaned):
        paragraph = paragraph.strip()
        if paragraph:
            pieces.extend(_split_long(paragraph, chunk_size))

    chunks: list[str] = []
    buffer = ""
    for piece in pieces:
        candidate = f"{buffer}\n\n{piece}" if buffer else piece
        if len(candidate) <= chunk_size:
            buffer = candidate
            continue
        if buffer:
            chunks.append(buffer)
            tail = buffer[-chunk_overlap:].lstrip() if chunk_overlap else ""
            buffer = f"{tail}\n\n{piece}".strip() if tail else piece
            # Overlap plus the new piece can exceed the budget; drop the overlap.
            if len(buffer) > chunk_size:
                buffer = piece
        else:
            buffer = piece
    if buffer:
        chunks.append(buffer)

    return [TextChunk(text=c, index=i) for i, c in enumerate(chunks)]
