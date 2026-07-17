# rag-kit Claude plugin: skill + MCP server + named collections

Date: 2026-07-16. Status: approved by Oliver.

## Goal

Make rag-kit usable from inside Claude (Claude Code and other MCP clients) with a
one-time install: a Claude Code plugin bundling a guided-setup **skill** and an **MCP
server**, plus a **named-collections** layer so one installation serves many folders,
each collection with its own embedding model and chunking strategy, scoped either
globally or to a single folder.

## Decisions (made during brainstorming)

1. **Packaging**: a Claude Code plugin in the rag-kit repo. Installed once via
   `/plugin install`; available in every project. No manual cloning — the plugin's MCP
   config launches the server with `uvx --from git+https://github.com/olivermorgan2/rag-kit`.
2. **Collections**: named collections stored side by side. A collection pins
   (folders, model, chunking); trying a different model/chunking = creating a sibling
   collection with the cost shown first. Switching = choosing which collection to query.
3. **Scope**: chosen per collection at creation — `global` (index under
   `~/.rag-kit/collections/<name>/`, folders anywhere, searchable from anywhere) or
   `local` (index under `<folder>/.rag-kit/<name>/`, lives with the project).
4. **Model choice**: curated model list (price/MTok, dimension, notes) + free-text
   escape hatch accepting any OpenRouter model ID. No live model-list fetching.
5. **Architecture**: **library mode** — the MCP server imports rag_kit's pipeline
   (scanner, indexer, hybrid_search) directly. No web server involved. The web UI
   remains available separately; an `open_ui` tool is explicitly phase 2.

## Deliverables (all in the rag-kit repo)

### 1. Collections registry — `rag_kit/collections.py`

- Registry file `~/.rag-kit/collections.json` mapping
  `name -> {scope, folders: [{path, include, exclude}], data_dir, embedding_provider,
  embedding_model, chunking_strategy, chunk_target_tokens, chunk_overlap_tokens,
  created_at}`.
- Global collection data dirs live under `~/.rag-kit/collections/<name>/`; local ones
  under `<folder>/.rag-kit/<name>/`.
- Functions: `list_collections()`, `create(...)`, `get(name)`, `delete(name)`
  (index data + registry entry only; never source files), and
  `settings_for(name) -> Settings` which builds a rag_kit `Settings` with the
  collection's `data_dir` and embedding/chunking values.
- On load, entries whose `data_dir` no longer exists are pruned with a warning
  (surfaced in `list_collections` output).
- Collection names: `[a-z0-9-]+`, unique.

### 2. MCP server — `rag_kit/mcp_server.py`

Official `mcp` Python SDK, stdio transport, exposed as a console script
`rag-kit-mcp` in `pyproject.toml`, behind an optional dependency extra `mcp`
(`uv sync --extra mcp`; `uvx --from 'rag-kit[mcp] @ git+...' rag-kit-mcp`).

Tools (all return structured JSON):

| Tool | Signature | Behavior |
|---|---|---|
| `list_collections` | `()` | Registry entries + per-collection document count and last-indexed time read from each registry DB. |
| `list_models` | `()` | The curated model table plus a note that any OpenRouter embedding-model ID is accepted, and the `local` (sentence-transformers, $0) option. |
| `create_collection` | `(name, folders, scope, model?, chunking?, target_tokens?, include?, exclude?)` | Validates folders exist and name is free; registers the collection; runs the indexer's `plan()` and returns file counts + estimated tokens + estimated cost. **Embeds nothing.** |
| `index_collection` | `(name, full_rebuild=false)` | Runs the index synchronously via the collection's `Settings`; returns final counts (new/modified/deleted/failed/chunks/tokens). |
| `search` | `(collection, query, top_k?)` | `hybrid_search` against the collection; returns rank, score, matched_by, path, title, heading, snippet, text, offsets, token_count. |
| `delete_collection` | `(name)` | Deletes the collection's data_dir and registry entry. Never touches watched source files. |

Curated model table (maintained in `mcp_server.py`, served by `list_models`):

| id | price/MTok | dim | note |
|---|---|---|---|
| `openai/text-embedding-3-small` | $0.02 | 1536 | default; strong quality/cost |
| `openai/text-embedding-3-large` | $0.13 | 3072 | higher quality, 6× cost |
| `qwen/qwen3-embedding-8b` | ~$0.01 | 4096 | strong multilingual, cheap |
| `local` (all-MiniLM-L6-v2) | $0 | 384 | fully offline; needs `--extra local` |

(Prices verified at implementation time; table is data, trivially editable.)

### 3. Claude Code plugin — `claude-plugin/`

- `.claude-plugin/marketplace.json` at the **repo root**, listing the plugin with its
  source path (`./claude-plugin`) — this is what makes
  `/plugin marketplace add olivermorgan2/rag-kit` work.
- `claude-plugin/.claude-plugin/plugin.json` manifest (name `rag-kit`, description, version).
- `claude-plugin/.mcp.json` MCP server config launching `rag-kit-mcp` via uvx from GitHub.
- `claude-plugin/skills/rag-kit/SKILL.md` — the skill (below).
- README section documenting install:
  `/plugin marketplace add olivermorgan2/rag-kit` then `/plugin install rag-kit`.

### 4. Skill — `claude-plugin/skills/rag-kit/SKILL.md`

Triggers: setting up a RAG / indexing a folder / searching or asking questions of
indexed documents / anything mentioning rag-kit collections.

Setup flow (conversational, one question at a time):
1. Check `OPENROUTER_API_KEY` in env. Absent → offer the keyless `local` provider or
   pause for the user to get a key.
2. Scope + name: default **local** collection named after the folder; offer global.
   For local scope, suggest adding `.rag-kit/` to `.gitignore`.
3. Model: show curated list via `list_models`; accept any OpenRouter ID.
4. Chunking: recommend `structure` for heading-rich markdown, `sentence` otherwise;
   note they produce identical chunks when sections fit inside the target size
   (the markdown parser pre-splits on headings).
5. `create_collection` → present the plan + cost → **explicit user confirmation** →
   `index_collection` → run one demo search to show it works.

Usage flow ("ask the book"): `search` the collection, then synthesize an answer from
the returned chunks, citing `path › heading` for every claim. Multiple collections →
ask which one (or search the obvious one by cwd). Model/chunking change requests →
explain sibling-collection approach, show cost before embedding.

## Error handling

- **Fingerprint mismatch** (config edited by hand): surface the kit's error naming
  stored vs current config; offer `full_rebuild` or a new collection.
- **Missing API key** at index/search time: clear message; suggest the local provider.
- **Concurrent index on one collection**: the kit's single-writer lock error is
  returned as a clean tool error ("an index is already running for this collection").
  The lock is per-process only: two separate Claude windows (two MCP server
  processes) indexing the same collection at the same time are not blocked across
  processes. This is a documented limitation, not corruption risk — worst case is
  wasted embedding spend from a redundant run. Decision: document it for v0.1
  rather than add a cross-process lockfile.
- **Vanished data dirs**: pruned on registry load, reported in `list_collections`.
- **Unknown collection name**: error listing available names.

## Testing

- pytest (fake embedding provider, tmp dirs): registry CRUD + pruning;
  create → index → search round trip; local vs global data_dir placement; sibling
  collection with different model/chunking coexisting with the original;
  delete removes index but not sources; fingerprint-mismatch error path.
- MCP tool handlers tested by direct invocation (no client needed).
- Manual acceptance: install the plugin from the local repo, run the full skill flow
  against the book corpus in `book-markdown/`.

## Out of scope

- JSON search endpoint in the web app (MCP supersedes the need for it here).
- Live OpenRouter model-list fetching.
- PyPI publication (uvx-from-git covers install).
- `open_ui` tool (phase 2).
- Watch mode / auto-reindexing.
