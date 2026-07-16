# Contributing to rag-kit

rag-kit is a reference implementation meant to be read, forked, and extended. Contributions
that keep the pipeline small, explicit, and readable are welcome.

## Development setup

```bash
uv sync
```

## Running tests

```bash
uv run pytest
```

The suite runs against a deterministic fake embedding provider (`rag_kit/embeddings/fake.py`),
so no API key or network access is needed. Please add tests alongside any change — unit tests
live in `tests/`, one file per module.

## Code style

- Python 3.11+, formatted and linted with ruff (line length 100 — see `pyproject.toml`):

```bash
uv run ruff check .
```

- No new runtime dependencies without discussion; the short dependency list is a feature.
- Modules communicate through the plain dataclasses in `rag_kit/types.py`; keep them
  serializable.

## Adding a parser

1. Implement the `Parser` protocol from `rag_kit/parsers/base.py`: a `parse(path) ->
   ParsedDocument` method that returns normalized text split into `Section`s (heading/page
   metadata where available). Raise `ParseError` on failure — it is recorded per file and never
   aborts an indexing run.
2. Register the new file type in `rag_kit/parsers/__init__.py`: add the extension to
   `SUPPORTED_TYPES` and a lazy-import branch to `get_parser()`.
3. Add tests in `tests/test_parsers.py` with a small fixture file.

## Adding a chunker

1. Implement the `Chunker` protocol from `rag_kit/chunkers/base.py`: a `name` attribute and a
   `chunk(doc: ParsedDocument) -> list[Chunk]` method returning ordered chunks with offsets and
   token counts.
2. Register the strategy in `rag_kit/chunkers/__init__.py`: add its name to `STRATEGIES` and a
   branch to the `get_chunker()` factory, and make sure `fingerprint_for()` captures every
   parameter that should trigger a reindex when changed (use `params_fingerprint`).
3. Add tests in `tests/test_chunkers.py`.

## Adding an embedding provider

1. Implement the `EmbeddingProvider` protocol from `rag_kit/embeddings/base.py`:
   `embed_texts`, `embed_query`, `provider_name`, `model_name`, and `dimension`.
2. Register it in the `get_provider()` factory in `rag_kit/embeddings/__init__.py`. Heavy
   optional dependencies must be imported lazily inside the provider (see
   `rag_kit/embeddings/local.py`) and gated behind an optional dependency group in
   `pyproject.toml`. API keys come from environment variables only.
3. Add tests in `tests/test_embeddings.py`.

Storage backends follow the same pattern: the `Registry` and `VectorStore` protocols live in
`rag_kit/store/base.py`.

## Before opening a PR

```bash
uv run ruff check .
uv run pytest
```

Both must pass. Keep PRs focused; if you are changing an interface in a `base.py`, explain why
in the PR description.
