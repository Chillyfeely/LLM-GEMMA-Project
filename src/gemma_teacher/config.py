"""Environment-backed settings for Postgres and Google GenAI."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Runtime configuration sourced from environment variables."""

    postgres_host: str
    postgres_port: int
    postgres_user: str
    postgres_password: str
    postgres_database: str
    google_api_key: str
    inference_backend: str
    ollama_host: str
    ollama_model: str


def load_settings_from_env(required_google_key: bool = True) -> Settings:
    """
    Loads settings from environment, optionally requiring GOOGLE_API_KEY.

    Applies python-dotenv if a .env file is present in the working directory.
    """

    load_dotenv()
    host = os.environ.get("POSTGRES_HOST", "127.0.0.1")
    port_raw = os.environ.get("POSTGRES_PORT", "5433")
    user = os.environ.get("POSTGRES_USER", "postgres")
    password = os.environ.get("POSTGRES_PASSWORD", "postgres")
    database = os.environ.get("POSTGRES_DB", "gemma")
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    port = int(port_raw)
    backend_raw = os.environ.get("GEMMA_INFERENCE_BACKEND", "ollama").strip().lower()
    if backend_raw not in ("ollama", "transformers"):
        raise ValueError(
            "GEMMA_INFERENCE_BACKEND must be either ollama or transformers."
        )
    ollama_host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    ollama_model = os.environ.get("OLLAMA_MODEL", "gemma4:e2b")
    if required_google_key and not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is required for ingestion and retrieval embeddings."
        )
    return Settings(
        postgres_host=host,
        postgres_port=port,
        postgres_user=user,
        postgres_password=password,
        postgres_database=database,
        google_api_key=api_key,
        inference_backend=backend_raw,
        ollama_host=ollama_host,
        ollama_model=ollama_model,
    )


def postgres_dsn(settings: Settings) -> str:
    """Builds a libpq-compatible connection URI for psycopg."""

    return (
        f"postgresql://{settings.postgres_user}:{settings.postgres_password}"
        f"@{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_database}"
    )
