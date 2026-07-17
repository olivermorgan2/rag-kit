---
name: rag-kit
description: Use when the user wants to set up a RAG over local files, index a folder of documents, search/ask questions of their indexed documents, or manage rag-kit collections (create, list, reindex, delete). Triggers include "index this folder", "build a RAG", "ask my book/docs/notes", "search my documents".
---

# rag-kit: local-document RAG collections

rag-kit indexes local folders (md / txt / pdf / docx) into named **collections** and
serves hybrid semantic + keyword search with file- and section-level provenance. The
MCP server (`rag-kit` in your tools) does the work; this skill is the operating manual.

## Core model

- A **collection** = folders + one embedding model + one chunking strategy + a private
  index. Different models/chunking = sibling collections that coexist.
- **Scope**: `local` (index lives in `<folder>/.rag-kit/<name>`, moves with the
  project) or `global` (lives in `~/.rag-kit/`, can watch many folders anywhere).
- Indexing costs money only for API models (fractions of a cent per book-sized
  corpus); `local` is $0 and offline. Cost is always previewed before embedding.

## Setup flow (first collection in a folder)

Ask one question at a time; recommend defaults instead of interrogating.

1. **Key check.** If using an API model, `OPENROUTER_API_KEY` must be set in the
   user's environment. If it is missing, offer: (a) fully local model — no key, $0,
   works offline; or (b) pause so the user can set a key (https://openrouter.ai/keys).
2. **Scope + name.** Default: `local` scope, collection named after the folder
   (lowercase, hyphens). Offer `global` if the user wants to search it from anywhere
   or watch several folders. For local scope, suggest adding `.rag-kit/` to
   `.gitignore`.
3. **Model.** Call `list_models` and show the table. Default
   `openai/text-embedding-3-small`. Any other OpenRouter embedding model ID is
   accepted (warn: cost preview uses a default price for unknown IDs).
4. **Chunking.** `structure` for heading-rich markdown/docx; `sentence` otherwise
   (the default). Note: when sections already fit inside the target size the two
   produce identical chunks, so don't agonize. `semantic` costs extra API calls;
   `token` is a baseline — neither is a default recommendation.
5. **Create + confirm cost.** Call `create_collection`. Show the returned plan
   (file counts, estimated tokens, estimated cost) and get explicit user confirmation
   before proceeding. Nothing is embedded until the next step.
6. **Index.** Call `index_collection`. Report the counts (files, chunks, tokens,
   failures).
7. **Prove it.** Run one `search` with a question the corpus should answer and show
   the top hit with its `path › heading`.

## Answering questions ("ask my docs")

1. `search(collection, query)` — reformulate the user's question into a short
   keyword-rich query when helpful; hybrid search's keyword leg works best with
   content words, not full sentences.
2. Synthesize the answer **only from returned chunks**. Cite every claim with
   `path › heading`. If the results clearly don't contain the answer, say so —
   scores are rank-normalized (top hit is always 1.0), so judge relevance from the
   text, never from the score.
3. Several collections? Check `list_collections` and pick the one whose folders
   match the current working directory; ask only when genuinely ambiguous.

## Changing model or chunking

Never mutate in place. Create a **sibling collection** with the new config
(`create_collection` with a new name), show the cost, index it, and let the user
compare and `delete_collection` the loser. If `index_collection` errors with a
fingerprint mismatch, follow its message: `full_rebuild=true` or a new collection.

## Failure modes

- **Missing API key** → offer the local model or pause for key setup (step 1).
- **"Unknown collection"** → `list_collections`, show what exists.
- **Empty search results** → confirm the collection was indexed (`doc_count` > 0);
  try a reformulated query; check the folder's include/exclude patterns.
- **Pruned collections** in `list_collections` output → tell the user their index
  data was deleted on disk; recreate + reindex if still wanted.
