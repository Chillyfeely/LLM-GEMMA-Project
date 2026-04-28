"""Text chunking with overlap suitable for textbook ingestion."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkParameters:
    """Controls how plain text is split into overlapping snippets."""

    max_chars: int = 900
    overlap_chars: int = 120


def chunk_plain_text(book_text: str, parameters: ChunkParameters) -> list[str]:
    """
    Splits a long string into overlapping windows of at most max_chars characters.

    Whitespace is normalized between chunks; empty input returns an empty list.
    """

    normalized = " ".join(book_text.split())
    if not normalized:
        return []
    segments: list[str] = []
    start_index = 0
    text_length = len(normalized)
    while start_index < text_length:
        end_index = min(start_index + parameters.max_chars, text_length)
        piece = normalized[start_index:end_index].strip()
        if piece:
            segments.append(piece)
        if end_index >= text_length:
            break
        next_start = max(0, end_index - parameters.overlap_chars)
        if next_start <= start_index:
            next_start = end_index
        start_index = next_start
    return segments
