"""Benchmark rag-kit at the PRD target scale (~10k documents / ~200k chunks).

Generates a synthetic Markdown corpus, indexes it with the deterministic fake
embedder (dimension 384, matching the local sentence-transformers provider, so
vector-search cost is realistic without API calls), then measures hybrid query
latency. Success criterion 4 in the PRD: query round-trip < 2s at this scale.

Usage:
    uv run python scripts/benchmark.py [--docs 10000] [--chunks-per-doc 20]
                                       [--dim 384] [--queries 30] [--workdir DIR]

Note: with an API embedding provider a real query adds one network round-trip
(typically 100-400 ms) on top of the local latencies reported here.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from rag_kit.chunkers import get_chunker
from rag_kit.config import Settings
from rag_kit.embeddings.fake import FakeEmbeddings
from rag_kit.indexer import Indexer
from rag_kit.search import hybrid_search
from rag_kit.store.chroma import ChromaVectorStore
from rag_kit.store.sqlite import SqliteRegistry

# ~800 estimated tokens (chars/4) per paragraph-block keeps one block ≈ one chunk.
WORDS = [
    f"{a}{b}"
    for a in ("lumen", "quart", "brind", "salvo", "tessel", "marrow", "cinder", "vela",
              "orchid", "pallid", "runic", "gable", "fjord", "kestrel", "umbral", "zephyr")
    for b in ("ate", "ine", "ock", "ander", "ilith", "orne", "ast", "ution",
              "amble", "iver", "ex", "unt", "aria", "osk", "eld", "ith")
]


def make_paragraph(rng: random.Random, marker: str | None = None) -> str:
    words = rng.choices(WORDS, k=520)  # ≈ 3.2k chars ≈ 800 estimated tokens
    if marker:
        words[rng.randrange(len(words))] = marker
    sentences = []
    i = 0
    while i < len(words):
        n = rng.randint(8, 16)
        sentences.append(" ".join(words[i : i + n]).capitalize() + ".")
        i += n
    return " ".join(sentences)


def generate_corpus(root: Path, docs: int, chunks_per_doc: int, rng: random.Random) -> list[str]:
    """Write synthetic .md files; returns one unique marker token per document."""
    root.mkdir(parents=True, exist_ok=True)
    markers = []
    for d in range(docs):
        marker = f"marker{d:05d}xq"
        markers.append(marker)
        parts = [f"# Synthetic document {d}\n"]
        for c in range(chunks_per_doc):
            parts.append(f"## Section {c}\n\n{make_paragraph(rng, marker if c == 0 else None)}\n")
        (root / f"doc-{d:05d}.md").write_text("\n".join(parts))
        if (d + 1) % 1000 == 0:
            print(f"  generated {d + 1}/{docs} docs", flush=True)
    return markers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=10_000)
    ap.add_argument("--chunks-per-doc", type=int, default=20)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--queries", type=int, default=30)
    ap.add_argument("--workdir", type=Path, default=None,
                    help="working directory (kept if given; otherwise a temp dir is deleted)")
    args = ap.parse_args()

    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="ragkit-bench-"))
    corpus_dir = workdir / "corpus"
    data_dir = workdir / "data"
    rng = random.Random(42)

    print(f"workdir: {workdir}")
    t0 = time.perf_counter()
    markers = generate_corpus(corpus_dir, args.docs, args.chunks_per_doc, rng)
    t_gen = time.perf_counter() - t0
    corpus_mb = sum(f.stat().st_size for f in corpus_dir.iterdir()) / 1e6
    print(f"corpus: {args.docs} docs, {corpus_mb:.0f} MB in {t_gen:.0f}s")

    settings = Settings(data_dir=data_dir, embedding_provider="fake")
    data_dir.mkdir(parents=True, exist_ok=True)
    registry = SqliteRegistry(data_dir / "registry.db")
    vectors = ChromaVectorStore(data_dir / "chroma")
    embedder = FakeEmbeddings(dimension=args.dim)
    chunker = get_chunker(settings.chunking_strategy, settings.chunk_target_tokens)
    registry.add_watched_folder(str(corpus_dir), "", "")

    indexer = Indexer(settings, registry, vectors, embedder, chunker)
    t0 = time.perf_counter()
    counts = indexer.run(on_progress=lambda e: (
        print(f"  indexed {e['done']}/{e['total']}", flush=True) if e["done"] % 1000 == 0 else None
    ))
    t_index = time.perf_counter() - t0
    print(f"index: {counts['chunks']} chunks from {args.docs} docs in {t_index:.0f}s "
          f"({counts['chunks'] / t_index:.0f} chunks/s)")

    # Query mix: rare per-doc markers (keyword-leg stress) + common-vocab phrases
    # (vector-leg stress at full recall depth).
    queries = [rng.choice(markers) for _ in range(args.queries // 2)]
    queries += [" ".join(rng.choices(WORDS, k=4)) for _ in range(args.queries - len(queries))]
    rng.shuffle(queries)

    latencies = []
    hits = 0
    for q in queries:
        t0 = time.perf_counter()
        results = hybrid_search(q, settings, registry, vectors, embedder)
        latencies.append(time.perf_counter() - t0)
        hits += bool(results)
    latencies.sort()
    summary = {
        "docs": args.docs,
        "chunks": counts["chunks"],
        "corpus_mb": round(corpus_mb),
        "dim": args.dim,
        "index_seconds": round(t_index, 1),
        "queries": len(queries),
        "queries_with_results": hits,
        "query_ms": {
            "min": round(latencies[0] * 1000, 1),
            "median": round(statistics.median(latencies) * 1000, 1),
            "p95": round(latencies[int(len(latencies) * 0.95) - 1] * 1000, 1),
            "max": round(latencies[-1] * 1000, 1),
        },
        "criterion_under_2s": latencies[-1] < 2.0,
    }
    print(json.dumps(summary, indent=2))

    if args.workdir is None:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
