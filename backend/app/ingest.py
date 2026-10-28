"""Ingestion pipeline: load -> chunk -> embed -> upsert.

Chunk IDs are content hashes, so re-ingesting an unchanged file is a no-op and
re-ingesting an edited file replaces only the chunks that actually changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .chunking import chunk_text
from .config import Settings
from .embeddings import Embedder
from .loaders import discover_files, load_bytes, load_file
from .vectorstore import VectorStore, chunk_id


@dataclass
class IngestResult:
    source: str
    chunks_added: int
    chunks_skipped: int
    characters: int

    @property
    def total_chunks(self) -> int:
        return self.chunks_added + self.chunks_skipped


class IngestionService:
    def __init__(self, store: VectorStore, embedder: Embedder, settings: Settings) -> None:
        self._store = store
        self._embedder = embedder
        self._settings = settings

    def ingest_text(
        self, text: str, source: str, extra_metadata: dict[str, Any] | None = None
    ) -> IngestResult:
        chunks = chunk_text(
            text,
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
        )
        if not chunks:
            return IngestResult(source=source, chunks_added=0, chunks_skipped=0, characters=0)

        ids = [chunk_id(source, c.index, c.text) for c in chunks]
        already_present = self._store.existing_ids(ids)

        pending = [
            (cid, chunk)
            for cid, chunk in zip(ids, chunks, strict=True)
            if cid not in already_present
        ]
        skipped = len(chunks) - len(pending)

        if pending:
            ingested_at = datetime.now(UTC).isoformat(timespec="seconds")
            texts = [chunk.text for _, chunk in pending]
            embeddings = self._embedder.embed_documents(texts)
            metadatas = []
            for _, chunk in pending:
                meta: dict[str, Any] = {
                    "source": source,
                    "chunk_index": chunk.index,
                    "chunk_count": len(chunks),
                    "ingested_at": ingested_at,
                    "embedding_model": self._embedder.name,
                }
                for key, value in (extra_metadata or {}).items():
                    # Chroma metadata values must be scalars.
                    if isinstance(value, (str, int, float, bool)):
                        meta[key] = value
                metadatas.append(meta)
            self._store.add(
                ids=[cid for cid, _ in pending],
                texts=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )

        return IngestResult(
            source=source,
            chunks_added=len(pending),
            chunks_skipped=skipped,
            characters=sum(len(c.text) for c in chunks),
        )

    def ingest_bytes(self, filename: str, data: bytes) -> IngestResult:
        document = load_bytes(filename, data)
        return self.ingest_text(
            document.text, source=filename, extra_metadata=document.metadata
        )

    def ingest_file(self, path: Path) -> IngestResult:
        document = load_file(path)
        return self.ingest_text(
            document.text,
            source=str(document.metadata.get("source", path.name)),
            extra_metadata=document.metadata,
        )

    def ingest_path(self, root: Path) -> list[IngestResult]:
        files = discover_files(root)
        if not files:
            raise FileNotFoundError(f"No supported documents found under {root}")
        return [self.ingest_file(path) for path in files]
