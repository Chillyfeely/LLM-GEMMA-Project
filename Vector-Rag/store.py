"""Vector-RAG-facing wrapper that re-exposes Postgres helper functions."""

from __future__ import annotations

import sys
from pathlib import Path

_repository_root_directory = Path(__file__).resolve().parents[1]
_candidate_src_directory_path = _repository_root_directory / "src"
_candidate_src_directory_text = str(_candidate_src_directory_path)

if _candidate_src_directory_path.is_dir() and _candidate_src_directory_text not in sys.path:
    sys.path.insert(0, _candidate_src_directory_text)

from gemma_teacher.vector_rag.store import (
    SimilarChunkHit,
    delete_chunks_for_document,
    insert_chunk_rows,
    search_top_chunks,
    search_top_chunks_bulk_text,
    upsert_document_by_source_hash,
)

__all__ = [
    "SimilarChunkHit",
    "delete_chunks_for_document",
    "insert_chunk_rows",
    "search_top_chunks",
    "search_top_chunks_bulk_text",
    "upsert_document_by_source_hash",
]
