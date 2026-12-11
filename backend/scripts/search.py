#!/usr/bin/env python3
"""Query the index from the command line, without generating an answer.

Useful for checking retrieval quality on its own, separate from whatever the
model later does with the passages.

    python backend/scripts/search.py "how does chunking work"
    python backend/scripts/search.py "retrieval threshold" --top-k 3 --full
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.embeddings import get_embedder  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Search the indexed documents.")
    parser.add_argument("query", help="What to search for")
    parser.add_argument("--top-k", type=int, default=None, help="How many passages")
    parser.add_argument(
        "--full", action="store_true", help="Print whole passages, not excerpts"
    )
    parser.add_argument(
        "--no-threshold",
        action="store_true",
        help="Ignore MAX_DISTANCE and show the closest matches regardless",
    )
    args = parser.parse_args()

    settings = get_settings()
    settings.ensure_dirs()
    store = VectorStore(settings.chroma_dir)

    if store.count() == 0:
        print("Nothing is indexed yet. Run scripts/ingest.py first.", file=sys.stderr)
        return 1

    embedder = get_embedder()
    chunks = store.query(
        embedder.embed_query(args.query),
        top_k=args.top_k or settings.top_k,
        max_distance=None if args.no_threshold else settings.max_distance,
    )

    if not chunks:
        print(f"No passage matched '{args.query}' closely enough.")
        print(
            f"The cutoff is MAX_DISTANCE={settings.max_distance}. "
            "Re-run with --no-threshold to see the nearest matches anyway."
        )
        return 0

    print(f"{len(chunks)} passage(s) for '{args.query}':\n")
    for position, chunk in enumerate(chunks, start=1):
        bar = "#" * round(chunk.score * 20)
        print(f"[{position}] {chunk.source}  chunk {chunk.chunk_index}")
        print(f"    {chunk.score:.0%} {bar}")
        body = chunk.text if args.full else chunk.text[:240].strip()
        for line in body.splitlines():
            print(f"    {line}")
        if not args.full and len(chunk.text) > 240:
            print("    ...")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
