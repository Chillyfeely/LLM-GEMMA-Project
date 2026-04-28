"""Load plain text or PDF textbook bytes from disk as UTF-8 suitable text."""

from __future__ import annotations

from pathlib import Path


def load_textbook_as_string(source_path: Path) -> str:
    """
    Loads book text from disk, supporting UTF-8 text files and basic PDF text extraction.

    Unknown suffixes default to UTF-8 decode with replacement for invalid bytes.
    """

    suffix = source_path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as missing_dependency:
            raise ImportError(
                "PDF desteği için pypdf gereklidir."
            ) from missing_dependency
        reader = PdfReader(str(source_path))
        pages: list[str] = []
        for page in reader.pages:
            extracted = page.extract_text() or ""
            pages.append(extracted)
        return "\n".join(pages)
    raw_bytes = source_path.read_bytes()
    return raw_bytes.decode(encoding="utf-8", errors="replace")
