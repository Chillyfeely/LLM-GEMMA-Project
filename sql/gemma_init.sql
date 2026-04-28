CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS gemma;

CREATE TABLE IF NOT EXISTS gemma.documents (
    document_id BIGSERIAL PRIMARY KEY,
    subject TEXT NOT NULL CHECK (subject IN ('fen_bilimleri', 'sosyal_bilimleri')),
    title TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    source_hash TEXT NOT NULL UNIQUE,
    language TEXT NOT NULL DEFAULT 'tr',
    grade INT NOT NULL DEFAULT 5,
    embedding_model TEXT NOT NULL,
    embedding_dimension INT NOT NULL CHECK (embedding_dimension > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS gemma.chunks (
    chunk_id BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES gemma.documents (document_id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(768) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chunks_document_chunk_unique UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx ON gemma.chunks
    USING hnsw (embedding vector_cosine_ops);
