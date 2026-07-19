# rag-kit

A clonable, local-document RAG (retrieval-augmented generation) kit. Point it at folders on
your machine, index Markdown / plain-text / PDF / DOCX files, and run hybrid
semantic + keyword search over them from a local web UI — with file- and section-level
provenance for every result.

rag-kit is a **reference implementation, not a packaged app**: you clone it, configure it, and
run it, or fork it as a well-structured starting point for your own RAG system. The pipeline is
explicit, hand-written Python — no LlamaIndex, no LangChain — so it can be read end to end.

| Search — hybrid results with provenance | Index — plan preview with cost estimate |
|---|---|
| ![Search view: ranked results with keyword/vector match badges, source path, section heading, and score](docs/images/search.png) | ![Index view: plan preview showing new/modified/deleted counts, estimated tokens and cost, and run controls](docs/images/index.png) |

## The privacy boundary

rag-kit is **local-first in file handling and storage**:

- Raw files, parsed text, metadata, and vector indexes never leave your machine. Everything is
  stored under a single local data directory (SQLite + Chroma).
- The web server binds to `127.0.0.1` only.
- There is no telemetry, analytics, or phone-home behavior of any kind.

It is **not fully offline in processing** by default: during indexing, extracted text chunks are
sent to the configured embedding endpoint (OpenRouter by default), and each search sends the
query string there too. That is the entire boundary — chunk text and queries out, vectors back.
The UI states this explicitly, and API-provider indexing runs show a cost estimate before they
start.

If you want a fully offline pipeline, use the [keyless local provider](#the-keyless-path-fully-local-embeddings).

## Prerequisites

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/)
- An [OpenRouter API key](https://openrouter.ai/keys) (skippable — see the
  [keyless path](#the-keyless-path-fully-local-embeddings))

Supported platforms: macOS and Linux. Windows is best-effort and untested.

## Quickstart

```bash
git clone https://github.com/olivermorgan2/rag-kit.git
cd rag-kit
uv sync

cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY=sk-or-...

uv run python -m rag_kit
```

Then open <http://127.0.0.1:8642> and:

1. Go to **Folders** and add the bundled sample corpus — enter the absolute path to
   `examples/corpus` (e.g. `/path/to/rag-kit/examples/corpus`) — or any folder of your own.
2. Go to **Index** and run an index. The pending plan (new / modified / deleted file counts)
   and the estimated embedding cost are shown before anything is sent to the API.
3. Go to **Search** and query your documents. Each result shows a snippet, the source path,
   title and section heading, a score, and whether it matched semantically, by keyword, or
   both — plus an action to open the source file with your OS default handler.

Re-running an index is incremental: unchanged files are skipped, and files deleted from disk
are removed from the index.

## Use from Claude (plugin)

rag-kit ships as a Claude Code plugin: a skill that walks you through setup plus an
MCP server exposing collections as tools (`create_collection`, `index_collection`,
`search`, `ask`, ...). One install works in every project — no cloning:

    /plugin marketplace add olivermorgan2/rag-kit
    /plugin install rag-kit@rag-kit

Requires [`uv`](https://docs.astral.sh/uv/) (the MCP server is fetched and run via
`uvx`). Set `OPENROUTER_API_KEY` in your environment, or choose the fully local
embedding model during setup. Collections can be **global** (`~/.rag-kit/`) or
**local** to a folder (`<folder>/.rag-kit/`), and each collection picks its own
embedding model and chunking strategy — so you can index many folders, or the same
folder several ways, side by side.

`search` returns raw ranked chunks with scores and provenance; `ask(collection,
question)` additionally synthesizes a grounded natural-language answer from those
chunks via the configured chat model (`chat_base_url` / `chat_model` settings, same
OpenRouter-by-default pattern as embeddings), returning `{"answer": ..., "citations":
[...]}` where citations reference the same chunk provenance `search` exposes.

Note: the indexing lock is per-process. Two Claude windows indexing the *same*
collection simultaneously are not blocked across processes — the result is wasted
embedding spend rather than corruption, but avoid it.

## Configuration

Configuration layers, lowest to highest precedence: built-in defaults → `config.yaml` →
environment variables (a `.env` file is supported). Copy `config.yaml.example` to `config.yaml`
to use file-based config. **API keys come only from the environment — never from
`config.yaml`.**

| `config.yaml` key | Environment variable | Default | Description |
|---|---|---|---|
| `data_dir` | `RAGKIT_DATA_DIR` | `data` | Directory holding the SQLite registry and Chroma vectors. |
| `port` | `RAGKIT_PORT` | `8642` | Web UI port. Host is always `127.0.0.1` (not configurable in v1). |
| `embedding_provider` | `RAGKIT_EMBEDDING_PROVIDER` | `openai_compatible` | `openai_compatible` or `local` (see the keyless path). |
| `embedding_base_url` | `RAGKIT_EMBEDDING_BASE_URL` | `https://openrouter.ai/api/v1` | Any OpenAI-compatible `/embeddings` endpoint. |
| `embedding_model` | `RAGKIT_EMBEDDING_MODEL` | `openai/text-embedding-3-small` | Embedding model name. |
| `embedding_price_per_mtok` | `RAGKIT_EMBEDDING_PRICE_PER_MTOK` | `0.02` | USD per million tokens, used for pre-run cost estimates. |
| `embedding_batch_size` | `RAGKIT_EMBEDDING_BATCH_SIZE` | `64` | Texts per embedding API request. |
| — (env only) | `RAGKIT_API_KEY` or `OPENROUTER_API_KEY` | — | Embedding API key. Never put keys in `config.yaml`. |
| `chunking_strategy` | `RAGKIT_CHUNKING_STRATEGY` | `sentence` | `sentence`, `token`, `semantic`, or `structure` (see below). |
| `chunk_target_tokens` | `RAGKIT_CHUNK_TARGET_TOKENS` | `800` | Target chunk size in (estimated) tokens. |
| `chunk_overlap_tokens` | `RAGKIT_CHUNK_OVERLAP_TOKENS` | `0` | Overlap for the `token` strategy. |
| `top_k` | `RAGKIT_TOP_K` | `10` | Results returned per query. |
| `max_context_tokens` | `RAGKIT_MAX_CONTEXT_TOKENS` | `2500` | Cap on total retrieved context per query. |
| `max_file_size_mb` | `RAGKIT_MAX_FILE_SIZE_MB` | `50` | Files larger than this are skipped. |
| `include_hidden` | `RAGKIT_INCLUDE_HIDDEN` | `false` | Whether the scanner descends into hidden files/dirs. |

Changing the embedding provider, model, or chunking strategy/parameters changes the
collection's compatibility fingerprint; the next run flags the collection as requiring a full
rebuild.

## Chunking strategies

Chunking is a pluggable strategy interface. The four shipped strategies follow the taxonomy and
findings of *A Systematic Analysis of Chunking Strategies for Reliable Question Answering*
([arXiv:2601.14123](https://arxiv.org/abs/2601.14123)):

| Strategy | Behavior | Notes |
|---|---|---|
| `sentence` (default) | Packs whole sentences into chunks up to the target size; never splits mid-sentence. | The paper's most cost-effective method; matches semantic chunking quality at typical sizes. |
| `token` | Fixed-size sliding window over tokens with configurable overlap. | Overlap defaults to 0 — the paper found overlap adds indexing cost with no quality benefit. |
| `semantic` | Sentence-preserving; merges adjacent sentences when their embedding cosine similarity exceeds 0.5, up to the target size. | The only strategy that calls the embedding provider at chunking time; that API cost is included in the pre-run estimate. |
| `structure` | Splits along document structure — Markdown/DOCX headings, PDF pages — falling back to sentence packing within oversized sections. | Chunks carry their heading in metadata. |

Defaults (per the paper): `sentence` strategy, 800-token target, overlap 0. The retrieved
context per query is capped at ~2,500 tokens by default, reflecting the paper's "context cliff"
finding.

## The keyless path: fully local embeddings

To run with no API key and no data leaving your machine at all, install the optional
sentence-transformers extra (a heavy torch dependency, kept out of the default install) and
switch the provider:

```bash
uv sync --extra local
RAGKIT_EMBEDDING_PROVIDER=local uv run python -m rag_kit
```

(or set `RAGKIT_EMBEDDING_PROVIDER=local` in `.env`, or `embedding_provider: local` in
`config.yaml`). Local runs always show an estimated cost of $0. The first run downloads the
embedding model (`all-MiniLM-L6-v2`) from Hugging Face; after that, indexing and search are
fully offline.

## Architecture

A local web application: Python backend, server-rendered UI (Jinja templates, no JS build
step), running entirely on your machine. The ingestion and query pipeline is explicit,
hand-written code with one module per stage:

```
rag_kit/
  scanner.py        # folder walking, include/exclude rules, hashing, change classification
  parsers/          # one parser per format (md, txt, pdf, docx), common Parser protocol
  chunkers/         # Chunker protocol + sentence, token, semantic, structure strategies
  embeddings/       # provider protocol + OpenAI-compatible client, local sentence-transformers
  store/            # SQLite registry (+ FTS5 keyword index), Chroma vector store
  search.py         # hybrid query: vector + FTS5, fused with reciprocal rank fusion
  indexer.py        # orchestration: scan -> parse -> chunk -> embed -> store; job state
  web/              # FastAPI app + Jinja templates (Folders, Index, Search views)
  config.py         # pydantic-settings: defaults < config.yaml < environment
  tokens.py         # dependency-free ~4 chars/token estimator (sizing + cost estimates)
  types.py          # shared dataclasses passed between pipeline stages
```

Each stage communicates through the plain dataclasses in `types.py` and is swappable behind a
small protocol (`parsers/base.py`, `chunkers/base.py`, `embeddings/base.py`, `store/base.py`).
See [CONTRIBUTING.md](CONTRIBUTING.md) for how to add a parser, chunker, or provider.

Storage: document/chunk metadata and job history live in SQLite (with an FTS5 virtual table
over chunk text for keyword search); vectors live in Chroma's persistent local mode. Both are
under `data_dir`. A query is embedded and matched against Chroma, run as a keyword query
against FTS5, and the two rankings are fused with reciprocal rank fusion.

## Running tests

```bash
uv run pytest
```

Tests use a deterministic fake embedding provider, so no API key or network access is required.
Lint with:

```bash
uv run ruff check .
```

## License

MIT — see [LICENSE](LICENSE).
