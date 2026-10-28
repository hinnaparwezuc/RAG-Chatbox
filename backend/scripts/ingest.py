#!/usr/bin/env python3
"""Ingest documents into the vector store from the command line.

python backend/scripts/ingest.py docs/sample_corpus
python backend/scripts/ingest.py path/to/handbook.pdf
python backend/scripts/ingest.py docs/ --reset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.ingest import IngestionService  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest documents for retrieval.")
    parser.add_argument("path", type=Path, nargs="?", help="File or directory to ingest")
    parser.add_argument("--reset", action="store_true", help="Drop the existing index first")
    parser.add_argument("--list", action="store_true", help="List indexed documents and exit")
    args = parser.parse_args()

    if args.path is None and not (args.list or args.reset):
        parser.error("give a file or directory to ingest, or use --list")

    settings = get_settings()
    settings.ensure_dirs()
    store = VectorStore(settings.chroma_dir)

    if args.list:
        for entry in store.sources():
            print(f"{entry['chunks']:>5}  {entry['source']}")
        print(f"\n{plural(store.count(), 'chunk')} indexed")
        return 0

    if args.reset:
        store.reset()
        print("Index reset.")

    if args.path is None:
        return 0

    if not args.path.exists():
        print(f"error: {args.path} does not exist", file=sys.stderr)
        return 1

    embedder = get_embedder()
    service = IngestionService(store, embedder, settings)
    print(f"Embedding with {settings.embedding_backend} ({embedder.name})")

    try:
        results = service.ingest_path(args.path)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    added = skipped = 0
    for result in results:
        added += result.chunks_added
        skipped += result.chunks_skipped
        note = f" ({result.chunks_skipped} unchanged)" if result.chunks_skipped else ""
        print(f"  {result.source}: {plural(result.chunks_added, 'new chunk')}{note}")

    print(f"\nDone. {plural(added, 'chunk')} added, {skipped} unchanged.")
    print(
        f"Index now holds {plural(store.count(), 'chunk')} "
        f"from {plural(len(store.sources()), 'document')}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
