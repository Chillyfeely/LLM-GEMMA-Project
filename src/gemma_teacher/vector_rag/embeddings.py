"""Google Gemini embedding calls used for ingestion and retrieval queries."""

from __future__ import annotations

from typing import Any, Literal

from google import genai
from google.genai import types as genai_types

from gemma_teacher.constants import GEMINI_EMBEDDING_DIMENSION, GEMINI_EMBEDDING_MODEL


def build_genai_client(api_key: str) -> genai.Client:
    """
    Builds a Gemini API client authenticated with GOOGLE_API_KEY-compatible input.
    """

    return genai.Client(api_key=api_key)


EmbeddingUsage = Literal["corpus_document", "user_query"]


def _embed_content_configuration(usage: EmbeddingUsage) -> genai_types.EmbedContentConfig:
    """Builds EmbedContentConfig with retrieval-oriented task types when available."""

    configuration_arguments: dict[str, Any] = {
        "output_dimensionality": GEMINI_EMBEDDING_DIMENSION,
    }
    task_type_value = _resolve_embedding_task_enum(usage)
    if task_type_value is not None:
        configuration_arguments["task_type"] = task_type_value
    return genai_types.EmbedContentConfig(**configuration_arguments)


def _resolve_embedding_task_enum(usage: EmbeddingUsage) -> Any:
    """Resolves EmbedContentTaskType members for corpus vs query when the SDK exposes them."""

    embedding_task_type = getattr(genai_types, "EmbedContentTaskType", None)
    if embedding_task_type is None:
        return None
    if usage == "corpus_document":
        return getattr(
            embedding_task_type,
            "RETRIEVAL_DOCUMENT",
            getattr(embedding_task_type, "EMBEDDING_TASK_TYPE_EMBEDDING_TYPE_UNSPECIFIED", None),
        )
    return getattr(
        embedding_task_type,
        "RETRIEVAL_QUERY",
        getattr(embedding_task_type, "EMBEDDING_TASK_TYPE_EMBEDDING_TYPE_UNSPECIFIED", None),
    )


def embed_strings(
    client: genai.Client,
    text_parts: list[str],
    usage: EmbeddingUsage,
) -> list[list[float]]:
    """
    Embeds multiple text segments with corpus vs query semantics when supported.

    Uses a fixed embedding model and dimension so vectors match Postgres storage.
    """

    if not text_parts:
        return []
    configuration = _embed_content_configuration(usage)
    batch_response = client.models.embed_content(
        model=GEMINI_EMBEDDING_MODEL,
        contents=text_parts,
        config=configuration,
    )
    embeddings_out: list[list[float]] = []
    for embedding_item in batch_response.embeddings:
        embeddings_out.append(list(embedding_item.values))
    return embeddings_out
