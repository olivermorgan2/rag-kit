# Changelog

All notable changes to rag-kit are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/), and versions follow semver.

## [1.1.0] - 2026-07-19

Grounded chat over the indexed corpus, a single-shot `ask` MCP tool, and
search refinements. Backwards-compatible with v1.0.0 collections.

### Chat
- Grounded conversation: condense-retrieve-answer orchestration
  (`rag_kit.chat.answer_turn`) over the existing `hybrid_search` pipeline, with
  numbered citations back to source files — FR-11
- Server-Sent Events streaming of answers token-by-token from FastAPI; a
  structured final event carries citations and token usage. Partial answers
  are discarded on client disconnect — FR-13
- Conversations and messages persist in SQLite (`conversations`, `messages`
  tables in the existing registry DB); sidebar lists, resumes, and deletes
  conversations — FR-11
- `OpenAICompatibleChat` client with configurable `base_url` (OpenRouter
  default) and `chat_model` setting; retry/backoff mirrors the embedding
  client; default model `anthropic/claude-haiku-4.5` — FR-14

### MCP
- `ask(collection, question) -> {answer, citations}` added to the existing
  collection-scoped MCP server (`rag_kit/mcp_server.py`): single-shot retrieve +
  synthesize, same grounding rules as chat — FR-15

### Search
- Chunking-strategy selector in the Index view (sentence / token / semantic /
  structure) plus target-size field; surfaces the existing incompatible-
  collection full-rebuild flow — FR-16
- Modified-date filter (`modified_after` / `modified_before`) on the web Search
  view and the MCP `search` tool; `hybrid_search` accepts the range and filters
  both legs — FR-17

## [1.0.0] - 2026-07-19

First release. Everything below is new.

### Ingestion
- Folder-based indexing with include/exclude globs, hidden-file and size rules
- Parsers for Markdown, plain text, PDF, and DOCX with per-file failure isolation
- Four pluggable chunking strategies per arXiv:2601.14123 — `sentence` (default),
  `token`, `semantic`, `structure` — recorded per collection so a strategy change
  is detected as requiring a full rebuild
- Incremental re-indexing via content hash + mtime: only new, modified, and
  deleted files are touched; deletions are removed from both stores
- Pre-run cost estimation for API embedding providers, shown before confirmation
- Single-writer job locking; interrupted runs converge on re-run

### Embeddings
- OpenRouter by default through one OpenAI-compatible client (configurable
  `base_url` works with OpenAI or any compatible endpoint), with retry/backoff
- Optional fully-local provider: `uv sync --extra local` (sentence-transformers)
- Deterministic fake provider for tests and CI (no key, no network)

### Search
- Hybrid retrieval: Chroma vector similarity + SQLite FTS5 keyword search,
  fused with reciprocal rank fusion; per-result match-type badges
- Filters by source folder and file type; retrieved context capped (~2.5k
  tokens) per the context-cliff finding of arXiv:2601.14123

### Web UI
- Server-rendered FastAPI + Jinja app bound to 127.0.0.1 only
- Search, Folders, and Index views; background index jobs with live progress;
  run history, parse-failure listing, delete-collection operation
- Persistent privacy note showing exactly what leaves the machine

### Repository
- MIT license, quickstart README with screenshots, sample corpus, golden
  retrieval tests, 162-test suite, CI on macOS + Linux, reproducible scale
  benchmark (`scripts/benchmark.py`)
