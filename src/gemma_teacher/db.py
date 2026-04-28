"""Postgres connectivity helpers."""

from __future__ import annotations

import psycopg
from psycopg import Connection

from pgvector.psycopg import register_vector

from gemma_teacher.config import Settings, postgres_dsn


def open_connection(settings: Settings) -> Connection:
    """
    Opens a psycopg connection to PostgreSQL with pgvector type registration enabled.
    """

    connection = psycopg.connect(postgres_dsn(settings), autocommit=False)
    register_vector(connection)
    return connection
