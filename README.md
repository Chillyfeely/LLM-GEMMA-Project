# Gemma Teacher — Turkish Grade 5 (Fen & Sosyal Bilgiler)

**Public repository:** [github.com/Chillyfeely/The-Gemma-4-Good-Hackathon](https://github.com/Chillyfeely/The-Gemma-4-Good-Hackathon) · *Gemma 4 Good Hackathon submission*

Grounded Q&A for Turkey’s 5th-grade **Fen Bilimleri** and **Sosyal Bilimleri** curricula. The stack combines **Google Gemini embeddings**, **PostgreSQL + pgvector** for textbook RAG, and **Gemma 4 E2B**–class generation via **Ollama** (default) or **Hugging Face Transformers** locally.

## Features

- Ingest textbooks (plain text / PDF via `pypdf`) into chunked vectors with deterministic SHA-256 hashing.
- Retrieval-augmented generation with Turkish system prompts anchored on retrieved excerpts.
- **Two inference backends:** Ollama (`gemma4:e2b` or any tag you configure) vs local `google/gemma-4-E2B-it`.
- CLI (`gemma-ingest`, `gemma-teach`) and Streamlit UI (`gemma-ui`).

## Screenshots — working state

Below are captures from this repository showing the assistant running with retrieval and generation enabled (exact UI text depends on your model tag and corpus).

### Grounded factual answer

RAG retrieves textbook-aligned snippets; the model answers within that context.

![Grounded answer illustrating textbook-aligned retrieval](docs/fact.png)

### Streamlit chat UI

Interactive session (`gemma-ui`) with the sidebar controls and conversation thread.

![Streamlit Gemma Teacher chat interface](docs/chat.png)

## Requirements

- **Python** 3.11+ ([uv](https://docs.astral.sh/uv/) recommended).
- **PostgreSQL** with the **pgvector** extension; a database such as `gemma`.
- `**GOOGLE_API_KEY`** — Gemini embedding API (development key from Google AI Studio / compatible endpoint).
- **Ollama** (when using default backend): model pulled locally, e.g. `ollama pull gemma4:e2b`.

Optional:

- NVIDIA GPU + CUDA stacks for local Transformers or for Ollama’s own GPU scheduling (outside Python).

## Quick start

1. Clone and install:
  ```bash
   git clone https://github.com/Chillyfeely/The-Gemma-4-Good-Hackathon.git
   cd The-Gemma-4-Good-Hackathon
   uv sync
  ```
2. Copy environment template and edit secrets:
  ```bash
   cp .env.example .env
  ```
3. Apply the SQL schema (once per DB):
  ```bash
   psql -h 127.0.0.1 -p 5433 -U postgres -d gemma -f sql/gemma_init.sql
  ```
   (Adjust host/port/user/db to match your instance.)
4. Ingest books:
  ```bash
   uv run gemma-ingest --path "path/to/book.pdf" --subject fen_bilimleri --title "Kitap başlığı"
  ```
   Subjects allowed: `fen_bilimleri`, `sosyal_bilimleri`.
5. Ask questions:
  ```bash
   uv run gemma-teach --prompt "Soru metniniz..."
  ```
6. Web UI:
  ```bash
   uv run gemma-ui
  ```

## Environment variables


| Variable                  | Purpose                                             |
| ------------------------- | --------------------------------------------------- |
| `POSTGRES_*`              | Host, port, user, password, database name.          |
| `GOOGLE_API_KEY`          | Gemini API key for embeddings.                      |
| `GEMMA_INFERENCE_BACKEND` | `ollama` (default) or `transformers`.               |
| `OLLAMA_HOST`             | Default `http://127.0.0.1:11434`.                   |
| `OLLAMA_MODEL`            | Default `gemma4:e2b` (must exist in `ollama list`). |
| `GEMMA_FORCE_DEVICE`      | Only when `transformers`: `cpu`, `cuda`, or `auto`. |
| `HF_TOKEN`                | Optional; higher Hugging Face Hub rate limits.      |


PyTorch CUDA wheels use the `pytorch-cu130` index in `pyproject.toml`; align with your driver or edit the index.

## Project layout

- `sql/gemma_init.sql` — schema `gemma`, `documents`, `chunks`, HNSW index.
- `src/gemma_teacher/` — ingestion, teacher, Streamlit UI, RAG helpers.
- `Vector-Rag/` — thin re-exports for older layout expectations.

## Documentation

- **Technical report:** [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) — architecture, data flow, and operational notes.

## License / competition

Built for educational / hackathon-style use; verify model and data licenses (Gemma terms, textbook rights, Gemini API usage) before public deployment.