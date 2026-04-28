"""Vector-RAG-facing wrapper that re-exposes grounded retrieval prompts."""

from __future__ import annotations

import sys
from pathlib import Path

_repository_root_directory = Path(__file__).resolve().parents[1]
_candidate_src_directory_path = _repository_root_directory / "src"
_candidate_src_directory_text = str(_candidate_src_directory_path)

if _candidate_src_directory_path.is_dir() and _candidate_src_directory_text not in sys.path:
    sys.path.insert(0, _candidate_src_directory_text)

from gemma_teacher.vector_rag.retrieve import (
    assemble_user_message,
    build_retrieval_context_for_question,
    embed_user_question_for_retrieval,
)

__all__ = [
    "assemble_user_message",
    "build_retrieval_context_for_question",
    "embed_user_question_for_retrieval",
]
