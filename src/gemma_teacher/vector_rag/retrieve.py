"""Orchestration helpers turning pgvector hits into prompts for Gemma."""

from __future__ import annotations

from psycopg import Connection

from gemma_teacher.vector_rag.embeddings import embed_strings
from gemma_teacher.vector_rag.store import search_top_chunks_bulk_text


def embed_user_question_for_retrieval(client, question_text: str) -> list[float]:
    """Embeds a single student question using retrieval-query semantics."""

    vectors = embed_strings(
        client,
        [question_text],
        usage="user_query",
    )
    if not vectors:
        raise RuntimeError("embedding service returned no vectors for the question")
    return vectors[0]


def build_retrieval_context_for_question(
    connection: Connection,
    genai_client,
    question_text: str,
    top_k: int,
) -> str:
    """
    Runs vector search after embedding the question and returns Turkish context text.

    Uses Gemini retrieval-query embeddings and pgvector cosine search across all subjects.
    """

    query_embedding = embed_user_question_for_retrieval(genai_client, question_text)
    return search_top_chunks_bulk_text(
        connection,
        query_embedding,
        top_k=top_k,
    )


def assemble_user_message(question_text: str, retrieved_chunks_text: str) -> str:
    """Formats the conversational user payload combining sources and an explicit prompt."""

    return (
        "Aşağıdaki Metin Özetleri doğrulanmış kaynaklardan gelmiştir. "
        "Yanıtında yalnızca bu özete dayan; eksik olduğunda nazikçe belirt.\n\n"
        f"Metin Özetleri:\n{retrieved_chunks_text}\n\n"
        f"Öğrencinin sorusu: {question_text}"
    )
