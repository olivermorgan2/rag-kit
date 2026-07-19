# PRD: rag-kit v1.1 — Chat, MCP, and search refinements

**Status:** Approved for implementation
**Baseline:** v1.0.0 (retrieval-only). This document only specifies what changes.

## Overview

v1.1 adds grounded conversation over the indexed corpus: a **chat view** where each
answer is synthesized by an LLM (via OpenRouter chat completions) from hybrid-retrieved
chunks, with numbered citations back to source files. The raw Search view remains a
first-class, unchanged surface — chat is for answers, search is for verification.

v1.1 also ships an **MCP server** exposing retrieval and question-answering to agent
clients, a **chunking-strategy selector** in the UI, and a **modified-date filter** on
search.

The privacy boundary widens in one specific, disclosed way: in chat, retrieved chunk
text and the conversation itself are sent to the configured chat-completion endpoint.
Everything else (files, indexes, chat history) stays local.

## Functional requirements

### FR-11. Chat with history

- New **Chat** view (flagship, first in the nav). Multi-turn conversation over the
  indexed corpus; Search, Folders, and Index views are unchanged.
- Conversations and messages persist in SQLite (`conversations`, `messages` tables in
  the existing registry DB). A sidebar lists conversations (title = first user message,
  truncated); any conversation can be resumed or deleted. No retention limit in v1.1.
- Each assistant message stores and displays its citations: numbered references
  [1], [2] linking to the retrieved chunks (path, heading, expandable excerpt —
  reusing the search-result rendering).
- An assistant answer must only make claims grounded in the retrieved chunks; when
  retrieval returns nothing relevant, the answer must say so rather than invent.

### FR-12. Retrieval per chat turn (rewrite-then-retrieve)

1. The new user message plus recent conversation history are sent to the chat model
   with a condense prompt, producing one standalone search query.
2. Hybrid search (existing `hybrid_search`, unchanged) runs on that query.
3. The answer prompt receives: system grounding instructions, the retrieved chunks
   with their citation numbers, conversation history (token-budgeted, most recent
   first), and the user message.
- The condense step is skipped on the first turn of a conversation (the message is
  already standalone).
- The rewritten query is stored on the message row and inspectable in the UI (a
  "searched for: …" disclosure under the answer) — retrieval transparency carries
  into chat.

### FR-13. Streaming

- Answers stream token-by-token via Server-Sent Events from FastAPI to the chat page
  (no build step; plain `EventSource`/fetch-reader JS, consistent with v1's inline-JS
  approach).
- The stream ends with a structured final event carrying citations and token usage;
  the completed message is persisted only when generation finishes (a client
  disconnect mid-stream discards the partial answer).
- Chat requires an API key; there is no local/fake chat provider beyond tests (tests
  use a deterministic fake chat client).

### FR-14. Chat provider and model

- Chat completions go through the same OpenAI-compatible pattern as embeddings: an
  `OpenAICompatibleChat` client with configurable `base_url` (OpenRouter default) and
  `chat_model` setting.
- Default model: a small/cheap tier, `anthropic/claude-haiku-4.5` (grounded QA over
  provided chunks does not need a frontier model; per-question cost stays at
  fractions of a cent). Configurable like every other setting.
- Retry/backoff behavior mirrors the embedding client. Errors surface in the chat UI
  as a failed assistant message that can be retried.
- Token usage per message is recorded (from the API response) and shown subtly in the
  UI; the footer privacy note is extended to name the chat endpoint.

### FR-15. MCP server

- `rag_kit/mcp_server.py` (already shipped pre-v1.1) runs a stdio MCP server
  (FastMCP) exposing collection-scoped tools: `list_models`, `list_collections`,
  `create_collection`, `index_collection`, `search`, and `delete_collection`.
  `list_collections` returns watched folders and document counts per collection.
- v1.1 adds `ask(collection, question) -> {answer, citations}` to that server:
  single-shot retrieve + synthesize (no conversation state), same grounding
  rules as chat.
- The MCP process is read-only with respect to the index (no indexing tools
  beyond `create_collection` / `index_collection` already present pre-v1.1).
- README gains a section with example client config (Claude Code / claude.ai
  connector snippet).

### FR-16. Chunking-strategy selector in UI

- The Index view gains a strategy dropdown (sentence / token / semantic / structure)
  plus target-size field, pre-filled from current settings.
- Changing it updates the stored settings and immediately surfaces the existing
  incompatible-collection state: the UI shows "full rebuild required" with the
  one-click rebuild button (mechanism already exists; this exposes it).
- Semantic strategy shows its extra embedding cost in the plan preview (already
  costed by the indexer).

### FR-17. Modified-date filter on search

- Search view gains optional "modified after / before" date inputs; `hybrid_search`
  accepts the range and filters both legs (documents.modified_at is already stored;
  it must be added to vector metadata on new indexing runs — old collections simply
  don't match date filters until reindexed, documented behavior).
- The same parameters are exposed on the MCP `search` tool.

## Non-functional deltas

- **Privacy:** chat sends retrieved chunk text + conversation to the chat endpoint;
  disclosed in the footer and README. Chat history is local-only. No telemetry.
- **Reliability:** a chat-model failure never corrupts state — the user message is
  kept, the failed assistant turn is retryable. MCP server failures are per-request.
- **Cost:** chat responses record actual token usage; README documents rough
  per-question cost at the default model.
- **Testing:** all chat logic testable with a deterministic fake chat client
  (scripted responses); SSE endpoint tested via TestClient streaming; MCP tools
  tested in-process. CI stays secret-free.

## Data model deltas

| Table | Change |
|---|---|
| `conversations` | new: `conversation_id`, `title`, `created_at`, `updated_at` |
| `messages` | new: `message_id`, `conversation_id`, `role`, `content`, `rewritten_query`, `citations` (JSON: chunk_id, rank), `model`, `prompt_tokens`, `completion_tokens`, `created_at` |
| vector metadata | add `modified_at` for date filtering (new runs only) |

## Module deltas

```
rag_kit/
  llm/              # new: OpenAICompatibleChat + FakeChat, shared retry logic
  chat.py           # new: condense prompt, answer prompt, grounding, orchestration
  mcp.py            # new: FastMCP server wrapping search/ask/list_folders
  search.py         # date-range parameters
  store/sqlite.py   # conversations/messages tables + CRUD
  web/              # chat view + SSE endpoint; index-view strategy selector;
                    # search-view date inputs
```

New dependency: `mcp` (FastMCP). No other additions.

## Milestones

1. **M5 — LLM layer:** `llm/` clients (real + fake), chat orchestration
   (condense → retrieve → grounded answer) as pure logic with tests.
2. **M6 — Chat UI:** persistence tables, chat view with sidebar, SSE streaming,
   citations rendering, retry, footer disclosure.
3. **M7 — Refinements:** chunking-strategy selector, date filter (search + store +
   vector metadata), README/config docs.
4. **M8 — MCP:** `rag_kit.mcp` server, tool tests, README client-config section,
   v1.1.0 tag + changelog.

## Out of scope for v1.1

Multi-collection support is pre-existing infrastructure this document didn't
originally account for (it predates v1.1); it is not new v1.1 scope. Chat
sharing/export, answer feedback signals, reranking, OCR, file watchers,
Windows CI, non-OpenRouter-compatible chat providers.
