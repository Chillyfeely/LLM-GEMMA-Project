"""CLI and library entry points for chunking, embedding, and loading vectors into Postgres."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from gemma_teacher.config import load_settings_from_env
from gemma_teacher.constants import GEMINI_EMBEDDING_DIMENSION, GEMINI_EMBEDDING_MODEL
from gemma_teacher.db import open_connection
from gemma_teacher.text_sources import load_textbook_as_string
from gemma_teacher.vector_rag.chunking import ChunkParameters, chunk_plain_text
from gemma_teacher.vector_rag.embeddings import build_genai_client, embed_strings
from gemma_teacher.vector_rag.store import (
    delete_chunks_for_document,
    insert_chunk_rows,
    upsert_document_by_source_hash,
)


def ingest_textbook_file(
    source_path: Path,
    subject_slug: str,
    display_title: str,
    chunk_parameters: ChunkParameters | None = None,
    embedding_batch_size: int = 48,
) -> int:
    """
    Computes a content hash, upserts metadata, deletes old vectors, chunks, embeds, and inserts.

    Re-running with the identical file contents replaces chunk rows deterministically via hash parity.
    """

    if chunk_parameters is None:
        chunk_parameters = ChunkParameters()
    raw_bytes = source_path.read_bytes()
    hex_digest = hashlib.sha256(raw_bytes).hexdigest()
    book_text = load_textbook_as_string(source_path)
    segments = chunk_plain_text(book_text, chunk_parameters)
    if not segments:
        raise ValueError(f"Dosya metin üretemedi veya çok kısa: {source_path}")
    settings = load_settings_from_env(required_google_key=True)
    genai_client = build_genai_client(settings.google_api_key)
    embedding_vectors: list[list[float]] = []
    index_pointer = 0
    total_segments = len(segments)
    while index_pointer < total_segments:
        batch_segment = segments[index_pointer : index_pointer + embedding_batch_size]
        batch_vectors = embed_strings(
            genai_client,
            batch_segment,
            usage="corpus_document",
        )
        embedding_vectors.extend(batch_vectors)
        index_pointer += embedding_batch_size
    if len(embedding_vectors) != len(segments):
        raise RuntimeError("embedding count did not equal chunk segment count")
    for vector in embedding_vectors:
        if len(vector) != GEMINI_EMBEDDING_DIMENSION:
            raise ValueError(
                f"Beklenen boyut={GEMINI_EMBEDDING_DIMENSION} alındı={len(vector)}"
            )
    document_id_value_placeholder: int | None = None
    connection_handle = open_connection(settings)
    try:
        document_id_value_placeholder = upsert_document_by_source_hash(
            connection_handle,
            subject=subject_slug,
            title=display_title,
            source_filename=source_path.name,
            source_hash=hex_digest,
        )
        delete_chunks_for_document(connection_handle, document_id_value_placeholder)
        metadatas = [
            {"chunk_index_hint": chunk_index_value} for chunk_index_value in range(len(segments))
        ]
        insert_chunk_rows(
            connection_handle,
            document_id_value_placeholder,
            segments,
            embedding_vectors,
            metadatas=metadatas,
        )
        connection_handle.commit()
    except Exception:
        connection_handle.rollback()
        raise
    finally:
        connection_handle.close()
    if document_id_value_placeholder is None:
        raise RuntimeError("document insert did not populate document_id")
    return document_id_value_placeholder


def main() -> None:
    """Console entry wired through ``gemma-ingest`` setuptools script."""

    parser = argparse.ArgumentParser(description="Ders kitabını vectör veritabanına yükler.")
    parser.add_argument(
        "--path",
        type=Path,
        required=True,
        help="Yüklenecek kitap dosyasının göreli veya tam yolu.",
    )
    parser.add_argument(
        "--subject",
        choices=("fen_bilimleri", "sosyal_bilimleri"),
        required=True,
        help="Öğretim alanı etiketi (Postgres doğrulama constraint ile uyumludur).",
    )
    parser.add_argument(
        "--title",
        type=str,
        required=True,
        help="Belgeler tablosunda gösterilen başlık.",
    )
    arguments = parser.parse_args()
    ingest_textbook_file(
        arguments.path,
        subject_slug=arguments.subject,
        display_title=arguments.title,
    )
    print(
        f"embedding_model={GEMINI_EMBEDDING_MODEL} embedding_dimension={GEMINI_EMBEDDING_DIMENSION}"
    )

