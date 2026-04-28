# Gemma Teacher — Technical Report

**Subtitle:** Retrieval-augmented pedagogical assistant for Turkish grade-five science and social studies, powered by Gemini embeddings, PostgreSQL pgvector, and Gemma-class generation (Ollama or Hugging Face).

**Audience:** Engineers reviewing architecture, judges evaluating hackathon submissions, or educators validating educational use.

---

## 1. Purpose and scope

This project delivers a domain-specific assistant aligned with Turkish national curriculum strands for **5th grade Fen Bilimleri** (natural sciences) and **Sosyal Bilimleri** (social sciences). Unlike a generic chatbot, answers are **grounded**: at query time the system retrieves textbook-aligned text segments from a **vector store** populated from official or teacher-approved book files, then passes those segments as context to a **Gemma**-family instruction-tuned model.

The implementation targets the **Gemma 4 Good** style of submission: local or self-hosted intelligence (Ollama path), explicit **retrieval** transparency, and multilingual (Turkish) pedagogy. The same codebase supports a **heavy** path (full model weights via Transformers + optional CUDA) and a **lightweight** path (Ollama daemon holding the runtime), while **embeddings** consistently use the **Google Gen AI** (`google-genai`) client with a fixed-output-dimension embedding model so vectors remain comparable across ingest and query.

---

## 2. High-level architecture

The system splits into three cooperating planes: **ingestion**, **retrieval**, and **generation**.

```mermaid
flowchart TB
  subgraph ingest [Ingestion]
    Files[Textbook files PDF or UTF-8]
    Split[Chunking with overlap]
    Emb[Google Gemini embed corpus]
    PGW[(PostgreSQL gemma schema)]
    Files --> Split --> Emb --> PGW
  end
  subgraph query [Online query]
    Q[Student question]
    QEmb[Google Gemini embed query]
    Sim[Cosine search top-k]
    Ctx[assemble_user_message]
    Gen[Ollama OR Transformers]
    Q --> QEmb --> Sim
    PGW --> Sim --> Ctx --> Gen
  end
```



- **Ingestion** is idempotent at the **document** level: raw bytes are hashed (SHA-256). The `documents` row is upserted by `source_hash`; all prior `chunks` for that logical book are deleted and re-inserted so re-running the pipeline after edits does not duplicate vectors.
- **Retrieval** embeds the student question with a **query-oriented** task embedding (when the SDK exposes retrieval query types) and ranks rows in `gemma.chunks` by **cosine distance** using pgvector’s `<=>` operator against an **HNSW** index (`vector_cosine_ops`).
- **Generation** composes a Turkish system prompt plus a user message that includes labeled retrieved excerpts, then calls either **Ollama’s HTTP chat API** (`ollama` Python client) or **Hugging Face** `AutoProcessor` + `AutoModelForCausalLM` + `apply_chat_template` / `generate` / `parse_response` depending on `GEMMA_INFERENCE_BACKEND`.

This separation allows **fast iteration on books** (re-embed and upsert) independently of **swapping the generative runtime** (Ollama tag vs local weights).

---

## 3. Persistence model

All structured data lives under PostgreSQL schema `**gemma`** (see `sql/gemma_init.sql`):


| Object                 | Role                                                                                                                                                                                                                                                                                                      |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `**vector` extension** | Enables `vector(n)` columns and distance operators. Must be installed server-side (Linux packages, Windows community builds, or container images that bundle pgvector).                                                                                                                                   |
| `**documents`**        | One row per book: curriculum `subject` (`fen_bilimleri` / `sosyal_bilimleri`), human `title`, filesystem `source_filename`, content `source_hash`, and metadata about which **embedding model name and dimension** were used at ingest so operators can detect accidental cross-model mixing.             |
| `**chunks`**           | Variable-length text `content`, ordinal `chunk_index`, optional JSON `metadata` (e.g. chunk hint), and `**embedding vector(768)`**, aligned with `EmbedContentConfig(output_dimensionality=768)` in application code. Unique constraint on `(document_id, chunk_index)` prevents collisions on re-ingest. |


The **768-dimensional** choice follows Google’s Matryoshka-style guidance: smaller than the default 3072 to save index size and distance work while remaining strong for semantic retrieval. If you change dimensionality, you must migrate the column type, rebuild the index, and re-embed **all** chunks.

---

## 4. Retrieval and prompting policy

Chunking is intentionally simple (character windows with overlap in `vector_rag.chunking`) to stay dependency-light and reproducible. Domain teams can later replace it with token-aware splitters tied to the same embedding tokenizer limits.

The **user** message bundles:

1. A short Turkish instruction to treat the following blocks as vetted study material.
2. Concatenated **retrieved** passages with titles and distance scores for traceability in logs (and optional UI expansion).
3. The original student query.

The **system** message states the assistant is a grade-five teacher, must stay within provided summaries, and must admit uncertainty rather than fabricate outside coverage. This is the main **safety lever** short of a separate moderation model; it should be reviewed with subject-matter experts for classroom appropriateness.

When **Ollama** is selected, the plain `messages[{role,content}]` list is forwarded; when **Transformers** is selected, the multimodal processor’s **chat template** (and optional “thinking” toggle) is preserved for parity with Google’s reference snippets for Gemma 4 E2B.

---

## 5. Inference backends — trade-offs


| Aspect         | Ollama (`ollama` package, default)                              | Transformers (local `google/gemma-4-E2B-it`)                               |
| -------------- | --------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Process memory | Python keeps only small clients; Ollama manages VRAM/RAM.       | Full model + vision/video processor deps in the venv process.              |
| Startup        | `preload` pings Ollama; first token after model load in Ollama. | Multi-GB download & load; device placement must avoid `meta` offload bugs. |
| Versioning     | Driven by `OLLAMA_MODEL` tag; must match curriculum testing.    | Driven by HF revision; pinned in `constants.py`.                           |
| Ops            | Separate service lifecycle, updates via `ollama pull`.          | Heavier CUDA/PyTorch matrix in `pyproject.toml`.                           |


Recommendation for classroom demos: **Ollama** on a capable laptop GPU. Recommendation for fully air-gapped or reproducible research runs: **Transformers** with pinned wheels and snapshot datasets.

---

## 6. Security, privacy, and compliance

- **API keys:** `GOOGLE_API_KEY` must never be committed; `.gitignore` excludes `.env`. Use least-privilege keys and rotate if leaked.
- **Student data:** If deployed beyond a personal machine, treat questions as personal data under KVKK/GDPR context; add logging policy, retention limits, and consent where required.
- **Textbooks:** Ensure copyright and license allow storage, chunking, and derivative embeddings; public hackathon demos should use openly licensed or original materials.
- **Network:** Ollama defaults to localhost; exposing it without authentication is unsafe. The Streamlit app should not be port-forwarded to the public internet without TLS and auth.

---

## 7. Performance and scaling notes

- **Embedding batching:** Ingest groups chunks into batches to reduce round trips to the Gemini API; tune `embedding_batch_size` if rate limits hit.
- **pgvector:** HNSW fits moderate corpora; for millions of chunks, monitor index build time, `maintenance_work_mem`, and consider partitioning by `subject` or `document_id` for filtered queries.
- **Streamlit:** `@st.cache_resource` holds one `TurkishGradeFiveTeacher` per worker **process** so the Transformers path does not reload weights every click; restart the Streamlit server when changing backend env vars.

---

## 8. Testing and reproducibility checklist

1. Postgres: `CREATE EXTENSION vector;` succeeds; `SELECT * FROM pg_extension WHERE extname='vector';`
2. Ingest two small `.txt` fixtures; verify counts in `documents`/`chunks`; re-ingest identical file and confirm chunk counts stable.
3. Run one query with `**GEMMA_INFERENCE_BACKEND=ollama`** and one with `**transformers`** (if GPU/RAM permits); compare answer latency and fidelity.
4. Capture versions: Python, `torch`, `transformers`, Ollama, PostgreSQL major, pgvector version, embedding model identifier.

---

## 9. References and extensions

- **Google Gen AI Python SDK:** embed_content, output dimensionality, task types — see Google AI Gemini embedding docs.
- **pgvector:** distance operators and HNSW — see `pgvector` GitHub readme.
- **Ollama API:** REST compatibility for chat completions — see Ollama documentation.
- **Future work:** Subject-specific filters in retrieval UI, citation spans with PDF page anchors, quantization for Transformers-only deployments, observability hooks (OpenTelemetry), and bilingual documentation for non-technical educators.

---

*Document version aligned with repository layout (`gemma-teacher` pyproject name, schema `gemma`, default Ollama model `gemma4:e2b`). Update this report when migrating embedding dimensions or renaming environment variables.*