# Product Requirements Document: rag-kit v1

**Status:** Approved for implementation
**Repository:** `github.com/olivermorgan2/rag-kit` (public)
**License:** MIT

## Overview

rag-kit is an open-source, clonable retrieval-augmented generation (RAG) kit for local documents. It indexes documents stored on a user's machine, generates embeddings through a configurable embedding API (OpenRouter by default), stores vectors and metadata locally, and provides grounded semantic + keyword search over the indexed corpus through a local web UI.

The kit is **local-first in file handling and storage**: raw files, parsed text, metadata, and vector indexes never leave the user's machine. It is **not fully offline in processing**: extracted text chunks and query strings are sent to the configured embedding provider during indexing and search. This boundary is a deliberate trade-off — it keeps the architecture small and the embedding quality high while preserving the core promise that source documents stay on the user's device. An optional local embedding provider removes even that boundary for users who want a fully offline pipeline.

rag-kit is a **reference implementation, not a packaged app**. Users clone the repository, configure it, and run it; developers fork it as a well-structured starting point for their own RAG systems. Every design decision below favors readability and adaptability over feature breadth.

## Product goal

v1 lets a user clone the repository, register one or more local folders, index supported document types, and run hybrid (semantic + keyword) search over those files — inspecting grounded source snippets with file- and section-level provenance. The product prioritizes reliable retrieval, transparent source display, and incremental re-indexing over conversational polish or agentic orchestration.

**Definition of done for v1:** a stranger with only the README and an OpenRouter API key can go from `git clone` to a successful query over their own documents in under 10 minutes.

## Users

1. **End users** — technically comfortable knowledge workers who clone the kit and run it over their own document folders (notes, papers, contracts, project archives). They need a working quickstart, clear privacy boundaries, and trustworthy results.
2. **Developers** — engineers who fork the kit as a foundation for their own RAG products or internal tools. They need clean module boundaries, an explicit (framework-free) pipeline they can read end-to-end, and pluggable provider/chunker interfaces.

Supported platforms: **macOS and Linux** (both covered by CI). Windows is best-effort and untested in v1.

## Problem statement

Users with large local document collections want semantic retrieval across heterogeneous files without uploading their corpus to a cloud application. The basic ingestion-and-query pattern is well understood; the real implementation complexity lives in robust parsing, incremental indexing, and result presentation. A successful v1 must solve five practical problems:

- Select local folders safely and predictably.
- Parse common document formats into normalized text for chunking and embedding.
- Maintain a local searchable index that updates correctly when files are added, changed, **or deleted**.
- Return useful source snippets with enough metadata for the user to trust the results.
- Be reproducible by strangers: install, configure, and verify without tribal knowledge.

## Product scope

### In scope for v1

- Folder-based indexing for user-selected local directories, with include/exclude rules.
- Ingest formats: Markdown, plain text, PDF, and DOCX.
- Text normalization, metadata extraction, and **pluggable chunking strategies** (see FR-4).
- Batched embedding via an **OpenAI-compatible embeddings API**, defaulting to OpenRouter; optional local sentence-transformers provider as a no-key alternative.
- Local vector storage (Chroma, persistent mode) plus a local SQLite metadata registry.
- **Hybrid search**: vector similarity fused with SQLite FTS5 keyword search.
- Retrieval results with source snippet, file path, document title, section heading, and rank/score.
- Incremental re-indexing driven by modified-time and content-hash checks, including **removal of index entries for deleted files**.
- **Pre-run cost estimation** for API-provider indexing jobs.
- A local web UI served from the user's machine, bound to `127.0.0.1` only.
- A sample corpus, quickstart, tests, and CI (see Repository requirements).

### Out of scope for v1

- OCR for scanned documents.
- Continuous background filesystem watchers.
- Native desktop packaging (Electron, Tauri, etc.) or pip-installable distribution.
- Answer synthesis (LLM-generated answers over retrieved chunks) — deferred to v1.1; the architecture must not preclude it.
- Local LLM inference.
- Email, browser history, image libraries, and other non-document sources.
- Cross-machine synchronization of the index.
- Multi-agent orchestration or autonomous workflows.
- Tested Windows support.

## Success criteria

v1 is successful when all of the following hold, each verifiable by a third party:

1. **Quickstart:** fresh clone → first successful query over the bundled sample corpus in ≤ 10 minutes, requiring only Python 3.11+, `uv`, and an OpenRouter API key.
2. **Incremental indexing:** after an initial index, a re-run touches only added, modified, and deleted files; unchanged files are skipped, and chunks belonging to deleted files are removed from both SQLite and the vector store.
3. **Retrieval quality floor:** the golden-corpus test suite passes — known queries against the sample corpus return the expected source files in the top-k results.
4. **Performance at target scale:** with a corpus of ~10,000 documents / ~200,000 chunks, a hybrid query round-trip (including one query-embedding API call) completes in under 2 seconds on a typical developer laptop.
5. **Privacy boundary:** raw files never leave the machine; only extracted chunk text and query strings are transmitted, and only to the user-configured embedding endpoint. The UI states this explicitly.
6. **Resilience:** a parse failure, API rate limit, or interrupted indexing job never corrupts the index; the job can be re-run and converges to a correct state.

## Functional requirements

### FR-1. Source selection

The user can register one or more root folders for indexing. Each root supports include/exclude rules by file extension and glob pattern, hidden-file behavior (default: excluded), and a maximum file size (default: 50 MB).

### FR-2. File scanning and change detection

The system scans registered folders recursively and maintains a registry of discovered files, recording path, source root, file type, size, last-modified timestamp, and a SHA-256 content hash. On each indexing run it classifies every file as unchanged, new, modified, or **deleted** (present in the registry, absent on disk), and processes only the last three categories.

### FR-3. Parsing and normalization

Supported file types are parsed into normalized text, retaining structural metadata where available: document title, section headings (Markdown/DOCX), and page numbers (PDF). Parsing failures are recorded per file with an error message, surfaced in the UI as file-level status, and never abort the indexing job.

### FR-4. Chunking (pluggable strategies)

Chunking is a strategy interface (`Chunker`) with four shipped implementations, following the taxonomy and findings of *A Systematic Analysis of Chunking Strategies for Reliable Question Answering* (arXiv:2601.14123):

| Strategy | Behavior | Notes |
|---|---|---|
| `sentence` (**default**) | Packs whole sentences into chunks up to the target size; never splits mid-sentence. | The paper's most cost-effective method; matches semantic chunking quality at typical sizes. |
| `token` | Fixed-size sliding window over tokens with configurable overlap. | Overlap defaults to **0** — the paper found overlap adds indexing cost with no quality benefit. |
| `semantic` | Sentence-preserving; merges adjacent sentences when their embedding cosine similarity exceeds 0.5, up to the target size. | The only strategy that calls the embedding provider at chunking time; its API cost is included in the pre-run estimate. |
| `structure` | Splits along document structure — Markdown/DOCX headings, PDF pages — falling back to sentence packing within oversized sections. | Chunks carry their heading in metadata. |

Defaults: `sentence` strategy, target size 800 tokens, overlap 0, chunk ordering preserved within each document. The active strategy and its parameters are recorded per collection; changing either flags the collection as requiring a full reindex (same mechanism as an embedding-model change). Chunks inherit document metadata.

### FR-5. Embedding generation

Chunk text is batched to a configured embedding provider behind a provider interface:

```
embed_texts(texts: list[str]) -> list[vector]
embed_query(text: str) -> vector
provider_name() -> str
model_name() -> str
dimension() -> int
```

Two implementations ship in v1:

- **`OpenAICompatibleEmbeddings` (default)** — an HTTP client for any OpenAI-compatible `/v1/embeddings` endpoint. Default `base_url` is OpenRouter (`https://openrouter.ai/api/v1`), giving access to OpenAI, Cohere, Google, and Mistral embedding models behind one API key. Pointing `base_url` at OpenAI or another compatible endpoint requires only config changes.
- **`LocalSentenceTransformers` (optional extra)** — a fully offline provider installed via an optional dependency group (heavy torch dependency stays out of the default install). Documented as the no-API-key path.

The provider, model name, and vector dimension are recorded per collection; a mismatch on a later run flags the collection as requiring a full reindex.

### FR-6. Cost estimation and disclosure

Before an indexing run that uses an API provider, the system estimates cost — total tokens to embed (including semantic-chunking calls when that strategy is active) multiplied by the configured per-token price — and displays it in the UI before the user confirms the run. Estimated and actual token counts are recorded per indexing run.

### FR-7. Local storage

Vectors are stored in Chroma (persistent local mode). Document and chunk metadata are stored in SQLite, including an FTS5 virtual table over chunk text for keyword search. All storage lives under a single configurable data directory.

### FR-8. Hybrid querying

A query is (a) embedded with the same provider/model used for the collection and matched against the vector store, and (b) run as a keyword query against FTS5. Results are fused with reciprocal rank fusion into a single ranking. Top-k defaults to 10, and the total retrieved context surfaced for a query is kept under ~2,500 tokens by default, reflecting the "context cliff" finding of arXiv:2601.14123. Results are filterable by source root and file type.

### FR-9. Result presentation

Each result shows an excerpt with the matched region, file path, document title and section heading when available, and a score/rank indicator. The UI indicates whether a result matched semantically, by keyword, or both. An action opens the source file with the OS default handler (`open` on macOS, `xdg-open` on Linux). The interface is optimized for inspectability — it should be easy to see *why* a chunk matched and whether the chunking strategy is working.

### FR-10. Index operations

Supported operations: create collection, index, reindex changed files (default), full rebuild, remove a watched folder (removing its documents from the index), and delete a collection. Each operation reports progress and completes with counts for succeeded, skipped, failed, and deleted files. **Only one indexing job may run at a time**; concurrent requests are rejected with a clear message while a job is active.

## Non-functional requirements

### Security and privacy

- The web server binds to `127.0.0.1` only. Binding to other interfaces is not a supported configuration in v1.
- API keys are supplied via environment variables only — never in config files, source, or the database. The repo ships a `.env.example`.
- The UI displays a persistent, plain-language privacy note: files and indexes stay local; chunk text and queries go to the configured embedding endpoint.
- No telemetry, analytics, or phone-home behavior of any kind.

### Reliability

- The ingestion pipeline tolerates file-level parse failures, API rate limits (with retry and exponential backoff), and interruption without corrupting the index.
- Indexing is idempotent: re-running after any failure converges to a correct state. Per-file state is committed atomically (a file is either fully indexed or not indexed).

### Performance

- Embedding requests are batched.
- The UI remains responsive during indexing; long jobs stream progress.
- Target scale for v1: ~10,000 documents / ~200,000 chunks, hybrid query < 2 s (see success criterion 4). Larger corpora are not a design goal for v1.

### Portability

- macOS and Linux, Python 3.11+, verified by CI on both platforms.
- No platform-specific code outside a small OS-integration module (file-open action).

### Extensibility

Source scanning, parsing, chunking, embedding, storage, search, and the web layer are independent modules with explicit interfaces. Adding a reranker, OCR parser, new chunker, new embedding provider, or an answer-synthesis layer must not require modifying existing modules — only adding new ones and registering them in config.

## Architecture

### Style

A local web application: Python backend, server-rendered UI (Jinja templates + htmx for interactivity), running on the user's machine. No native shell, no SPA build step — this keeps the clone-and-run path short and the codebase readable.

### Pipeline

The ingestion and query pipeline is **explicit, hand-written code — no LlamaIndex or LangChain**. For a kit meant to be read and forked, a small explicit pipeline is more robust and more instructive than a heavy framework dependency. Parsing dependencies stay minimal: `pypdf` (PDF), `python-docx` (DOCX), stdlib for Markdown/plain text.

### Module layout

```
rag_kit/
  scanner.py        # folder walking, include/exclude, hashing, change classification
  parsers/          # one parser per format, common Parser protocol
  chunkers/         # Chunker protocol + sentence, token, semantic, structure
  embeddings/       # Provider protocol + OpenAICompatibleEmbeddings, LocalSentenceTransformers
  store/            # SQLite registry (+ FTS5), Chroma vector store
  search.py         # hybrid query + reciprocal rank fusion
  indexer.py        # orchestration: scan → parse → chunk → embed → store, job state
  web/              # FastAPI app, Jinja templates, htmx views
  config.py         # pydantic-settings: config.yaml + .env
```

### Stack summary

| Concern | Choice |
|---|---|
| Language / runtime | Python 3.11+, managed with `uv` |
| Web framework | FastAPI |
| UI | Jinja + htmx (server-rendered) |
| Metadata store | SQLite (with FTS5) |
| Vector store | Chroma, persistent local mode |
| Default embeddings | OpenRouter (OpenAI-compatible client) |
| Optional embeddings | sentence-transformers (optional dependency group) |
| Config | `config.yaml` + `.env` via pydantic-settings |

## Core data model

| Table | Purpose |
|---|---|
| `watched_folders` | Registered source roots and inclusion rules. |
| `documents` | File-level registry: `doc_id`, `path`, `source_root`, `file_type`, `size`, `file_hash`, `modified_at`, `parse_status`, `parse_error`, `last_indexed_at`, `deleted_at` (tombstone set when the file disappears from disk; its chunks and vectors are removed in the same run). |
| `chunks` | `chunk_id`, `doc_id`, `chunk_index`, `heading`, `text`, `start_offset`, `end_offset`, `token_count`. Mirrored into a `chunks_fts` FTS5 virtual table. |
| `collections` | Embedding provider, model, dimension, chunking strategy + parameters — the compatibility fingerprint checked before every run. |
| `index_runs` | Job history: timestamps, per-category counts (new/modified/deleted/failed/skipped), estimated vs. actual tokens, status. |
| `settings` | App configuration not captured in `config.yaml`. |

## Key workflows

### Indexing

1. User registers a folder (or triggers a run on existing roots).
2. Scanner walks roots, applies include/exclude rules, computes hashes, and classifies files: new / modified / deleted / unchanged.
3. If an API provider is active, the system shows the estimated embedding cost and waits for confirmation.
4. New and modified files are parsed; failures are recorded and skipped.
5. Parsed text is chunked with the collection's configured strategy.
6. Chunks are batched to the embedding provider with retry/backoff.
7. Vectors go to Chroma; metadata and FTS entries go to SQLite; per-file commits are atomic.
8. Deleted files' chunks and vectors are removed; documents are tombstoned.
9. The run completes with per-category counts and actual token usage.

### Query

1. User enters a query, optionally with source-root or file-type filters.
2. The query is embedded (same provider/model as the collection) and run against Chroma; in parallel it runs against FTS5.
3. Both rankings are fused with reciprocal rank fusion; top-k results (default 10, ≤ ~2.5k tokens of context) are returned.
4. The UI renders ranked results with provenance, match-type indicators, and an open-file action.

## UI requirements

Four views, optimized for clarity and debuggability over polish:

- **Folders** — registered roots, their rules, and per-root document counts.
- **Index** — job status and history, per-run counts, per-file parse failures, cost estimates, and the run/rebuild controls.
- **Search** — query input, filters, ranked results with snippets, match-type badges, and scores.
- **Result detail** — full excerpt in context, metadata, chunk boundaries, and the open-file action.

A persistent footer or banner carries the privacy note (local storage vs. external embedding calls) and links to the provider configuration.

## Repository requirements

These are product requirements, not afterthoughts — they are what makes the kit implementable by strangers:

- **License:** MIT (`LICENSE` file at root).
- **README** with: what it is, the privacy boundary, prerequisites, quickstart (clone → `uv sync` → set `OPENROUTER_API_KEY` → index sample corpus → query), configuration reference, and screenshots.
- **Sample corpus** in `examples/corpus/` — a handful of Markdown, TXT, PDF, and DOCX files with known content, used by both the quickstart and the golden tests.
- **`.env.example`** documenting every environment variable.
- **Tests (pytest):** unit tests per module, plus a **golden-corpus retrieval test** — index `examples/corpus/` and assert that known queries return the expected files in the top-k. Tests run against a deterministic fake embedder (or the local provider) so CI requires no API secrets.
- **CI (GitHub Actions):** lint (ruff) + tests on macOS and Linux, on every PR and push to main.
- **CONTRIBUTING.md** stub: how to run tests, code style, how to add a parser/chunker/provider.
- **Releases:** semver git tags; a CHANGELOG once v1 ships.

## Risks and trade-offs

- **External embedding API by default.** Simplifies the stack and gives access to state-of-the-art embedding models through one OpenRouter key, but sends extracted text to a third party and costs money. Mitigations: explicit UI disclosure, pre-run cost estimates, and the optional fully-local provider.
- **Per-machine index.** Avoiding index synchronization keeps v1 simple; different machines may hold different index states. Acceptable for v1.
- **Chroma as a dependency.** Heavier than raw FAISS, but its persistent local mode removes a lot of bookkeeping code. The `store/` interface keeps it swappable.
- **Server-rendered UI.** Less slick than React, but eliminates a JS build chain from the clone-and-run path. htmx covers the needed interactivity (progress polling, live search).

## Milestones

1. **M1 — Core ingestion:** scanner, parsers, chunker interface with `sentence` + `token` strategies, OpenRouter embedding client, SQLite + Chroma persistence, CLI-triggerable index run.
2. **M2 — Search:** query embedding, hybrid FTS5 + vector search with rank fusion, web UI (folders, index, search, result detail).
3. **M3 — Incremental indexing:** change classification incl. deleted-file cleanup, resumable/idempotent runs, job history, cost estimation, `semantic` + `structure` chunkers, local provider extra.
4. **M4 — Public-repo hardening:** README + quickstart, sample corpus, golden tests, CI on macOS + Linux, `.env.example`, CONTRIBUTING, v1.0.0 tag.

**v1.1 (post-v1):** optional answer synthesis over retrieved chunks via OpenRouter chat models, with the raw retrieval view remaining the first-class verification interface.

## Decided defaults

All previously open decisions are resolved:

| Decision | Choice |
|---|---|
| Distribution model | Clonable kit / reference implementation |
| Default embedding provider | OpenRouter (OpenAI-compatible client, configurable base URL) |
| Keyless option | sentence-transformers via optional dependency group |
| Vector store | Chroma (persistent local mode) |
| Frontend | Server-rendered Jinja + htmx |
| Ingestion framework | None — explicit hand-written pipeline |
| Default chunking | `sentence`, 800-token target, overlap 0 (per arXiv:2601.14123) |
| Search | Hybrid: vector + FTS5, reciprocal rank fusion |
| Answer synthesis | Deferred to v1.1 |
| Platforms | macOS + Linux (CI-verified); Windows best-effort |
| License | MIT |
