"""ChromaDB wrapper.

Embeddings are computed by ``app.embeddings`` and passed in explicitly rather
than letting Chroma pick its own embedding function, so the same vectors are
used at write time and query time and the model is swappable from config.
"""

from __future__ import annotations

import contextlib
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

COLLECTION_NAME = "documents"


@dataclass
class RetrievedChunk:
    id: str
    text: str
    source: str
    chunk_index: int
    distance: float
    metadata: dict[str, Any]

    @property
    def score(self) -> float:
        """Cosine similarity in 0..1, derived from Chroma's cosine distance."""
        return max(0.0, min(1.0, 1.0 - self.distance))


def chunk_id(source: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source}:{index}:{text}".encode()).hexdigest()
    return digest[:32]


class VectorStore:
    def __init__(self, persist_dir: Path, collection_name: str = COLLECTION_NAME) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True),
        )
        self._collection_name = collection_name
        self._collection = self._get_or_create()

    def _get_or_create(self):
        try:
            return self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception:  # pragma: no cover - older/newer Chroma metadata schemas
            return self._client.get_or_create_collection(name=self._collection_name)

    # --- writes ---

    def add(
        self,
        ids: list[str],
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> int:
        if not ids:
            return 0
        self._collection.upsert(
            ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas
        )
        return len(ids)

    def delete_source(self, source: str) -> int:
        existing = self._collection.get(where={"source": source}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def reset(self) -> None:
        # The collection may not exist yet, which is not an error here.
        with contextlib.suppress(Exception):
            self._client.delete_collection(self._collection_name)
        self._collection = self._get_or_create()

    # --- reads ---

    def existing_ids(self, ids: list[str]) -> set[str]:
        if not ids:
            return set()
        found = self._collection.get(ids=ids, include=[])
        return set(found.get("ids") or [])

    def query(
        self, embedding: list[float], top_k: int = 5, max_distance: float | None = None
    ) -> list[RetrievedChunk]:
        if self.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas", "distances"],
        )

        chunks: list[RetrievedChunk] = []
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        for cid, text, meta, distance in zip(
            ids, documents, metadatas, distances, strict=True
        ):
            meta = dict(meta or {})
            if max_distance is not None and distance > max_distance:
                continue
            chunks.append(
                RetrievedChunk(
                    id=cid,
                    text=text or "",
                    source=str(meta.get("source", "unknown")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    distance=float(distance),
                    metadata=meta,
                )
            )
        return chunks

    def count(self) -> int:
        return int(self._collection.count())

    def sources(self) -> list[dict[str, Any]]:
        """Group stored chunks by source document."""
        records = self._collection.get(include=["metadatas"])
        grouped: dict[str, dict[str, Any]] = {}
        for meta in records.get("metadatas") or []:
            meta = dict(meta or {})
            source = str(meta.get("source", "unknown"))
            entry = grouped.setdefault(
                source,
                {
                    "source": source,
                    "chunks": 0,
                    "file_type": meta.get("file_type", ""),
                    "ingested_at": meta.get("ingested_at", ""),
                },
            )
            entry["chunks"] += 1
        return sorted(grouped.values(), key=lambda e: e["source"])
