"""PostgreSQL insert and similarity search helpers for chunked embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from psycopg import Connection
from psycopg.types.json import Json

from gemma_teacher.constants import GEMINI_EMBEDDING_DIMENSION, GEMINI_EMBEDDING_MODEL


@dataclass(frozen=True)
class SimilarChunkHit:
    """One retrieved chunk paired with cosine distance."""

    chunk_id: int
    document_title: str
    subject: str
    content: str
    metadata: Mapping[str, Any]
    distance_cosine: float


def upsert_document_by_source_hash(
    connection: Connection,
    subject: str,
    title: str,
    source_filename: str,
    source_hash: str,
) -> int:
    """
    Inserts or updates a textbook row keyed by SHA-256 hex content hash.

    Returns the surrogate document identifier used by chunk rows.
    """

    embedding_dimension = GEMINI_EMBEDDING_DIMENSION
    embedding_model = GEMINI_EMBEDDING_MODEL
    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO gemma.documents (
                subject, title, source_filename, source_hash,
                embedding_model, embedding_dimension
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (source_hash) DO UPDATE SET
                title = EXCLUDED.title,
                subject = EXCLUDED.subject,
                source_filename = EXCLUDED.source_filename,
                embedding_model = EXCLUDED.embedding_model,
                embedding_dimension = EXCLUDED.embedding_dimension
            RETURNING document_id;
            """,
            (
                subject,
                title,
                source_filename,
                source_hash,
                embedding_model,
                embedding_dimension,
            ),
        )
        row = cursor.fetchone()
        if row is None:
            raise RuntimeError("document upsert did not return document_id")
        return int(row[0])


def delete_chunks_for_document(connection: Connection, document_id: int) -> None:
    """Removes all chunk rows for a document before re-inserting idempotently."""

    with connection.cursor() as cursor:
        cursor.execute(
            "DELETE FROM gemma.chunks WHERE document_id = %s;",
            (document_id,),
        )


def insert_chunk_rows(
    connection: Connection,
    document_id: int,
    chunk_texts: Sequence[str],
    embeddings: Sequence[Sequence[float]],
    metadatas: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """
    Inserts chunk rows with aligned embeddings and optional JSON metadata per row.

    Expects equal-length parallel lists of texts, vectors, and metadata entries.
    """

    if len(chunk_texts) != len(embeddings):
        raise ValueError("chunk_texts and embeddings must have equal length")
    if metadatas is not None and len(metadatas) != len(chunk_texts):
        raise ValueError("metadatas length must match chunk_texts when provided")
    rows: list[tuple[Any, ...]] = []
    for index, text_value in enumerate(chunk_texts):
        metadata_json = Json({})
        if metadatas is not None:
            metadata_json = Json(dict(metadatas[index]))
        rows.append(
            (
                document_id,
                index,
                text_value,
                metadata_json,
                list(embeddings[index]),
            ),
        )
    with connection.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO gemma.chunks (document_id, chunk_index, content, metadata, embedding)
            VALUES (%s, %s, %s, %s, %s::vector);
            """,
            rows,
        )


def search_top_chunks(
    connection: Connection,
    query_embedding: Sequence[float],
    top_k: int,
    subject_filter: str | None = None,
) -> list[SimilarChunkHit]:
    """
    Returns nearest chunks by cosine distance using the pgvector HNSW index.

    Optionally restricts results to one curriculum subject slug.
    """

    if subject_filter is None:
        query_sql = """
            SELECT c.chunk_id, d.title, d.subject, c.content, c.metadata,
                   c.embedding <=> %s::vector AS distance_cosine
            FROM gemma.chunks c
            JOIN gemma.documents d ON d.document_id = c.document_id
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s;
            """
        params = (
            list(query_embedding),
            list(query_embedding),
            top_k,
        )
    else:
        query_sql = """
            SELECT c.chunk_id, d.title, d.subject, c.content, c.metadata,
                   c.embedding <=> %s::vector AS distance_cosine
            FROM gemma.chunks c
            JOIN gemma.documents d ON d.document_id = c.document_id
            WHERE d.subject = %s
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s;
            """
        params = (
            list(query_embedding),
            subject_filter,
            list(query_embedding),
            top_k,
        )
    hits: list[SimilarChunkHit] = []
    with connection.cursor() as cursor:
        cursor.execute(query_sql, params)
        for fetched in cursor.fetchall():
            hits.append(
                SimilarChunkHit(
                    chunk_id=int(fetched[0]),
                    document_title=str(fetched[1]),
                    subject=str(fetched[2]),
                    content=str(fetched[3]),
                    metadata=dict(fetched[4]),
                    distance_cosine=float(fetched[5]),
                ),
            )
    return hits


def search_top_chunks_bulk_text(
    connection: Connection,
    query_embedding: Sequence[float],
    top_k: int,
) -> str:
    """
    Convenience helper turning search hits into a single Turkish context blob.

    Subjects remain implicit in each chunk grouping label.
    """

    hits = search_top_chunks(
        connection,
        query_embedding,
        top_k=top_k,
        subject_filter=None,
    )
    pieces: list[str] = []
    for hit in hits:
        label = hit.document_title.strip()
        block = (
            f"[Konu kaynağı: {label}] (mesafe={hit.distance_cosine:.4f})\n"
            f"{hit.content.strip()}"
        )
        pieces.append(block)
    return "\n\n---\n\n".join(pieces)
