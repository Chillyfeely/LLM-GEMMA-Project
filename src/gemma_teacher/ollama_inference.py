"""Delegates chat completions to a locally running Ollama daemon."""

from __future__ import annotations

from gemma_teacher.config import Settings


def fetch_chat_reply_from_ollama(
    runtime_settings: Settings,
    conversation_messages: list[dict[str, str]],
    max_prediction_tokens: int,
) -> tuple[dict[str, str], str]:
    """
    Streams a grounded chat completion from Ollama and mirrors Hugging Face parse payload shape.

    Returns a pseudo-parsed assistant dict alongside the normalized plain text continuation.
    """

    import ollama

    client_object = ollama.Client(host=runtime_settings.ollama_host.strip())
    chat_response_bundle = client_object.chat(
        model=runtime_settings.ollama_model,
        messages=conversation_messages,
        options={"num_predict": max_prediction_tokens},
    )
    message_object = getattr(chat_response_bundle, "message", None)
    content_piece = getattr(message_object, "content", None) if message_object else None
    if isinstance(content_piece, str) and content_piece.strip():
        cleaned_body = content_piece.strip()
        return {"role": "assistant", "content": cleaned_body}, cleaned_body

    textual_fallback_piece = getattr(chat_response_bundle, "response", None)
    fallback_body = textual_fallback_piece if isinstance(textual_fallback_piece, str) else ""
    sanitized_body = fallback_body.strip()
    return {"role": "assistant", "content": sanitized_body}, sanitized_body


def verify_ollama_runtime_reachable(runtime_settings: Settings) -> None:
    """Raises promptly when the Ollama host cannot enumerate models."""

    import ollama

    client_object = ollama.Client(host=runtime_settings.ollama_host.strip())
    client_object.list()
