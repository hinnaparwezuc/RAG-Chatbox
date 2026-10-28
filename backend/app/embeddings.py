"""Embedding backends.

Two implementations behind one protocol:

* ``SentenceTransformerEmbedder`` — the real one. Runs all-MiniLM-L6-v2 locally,
  so embedding costs nothing and needs no network after the first download.
* ``HashingEmbedder`` — a deterministic bag-of-words hash. No model download, so
  CI and offline development work without pulling ~1 GB of torch. Retrieval
  quality is poor; it exists to keep the pipeline testable, not to be used.

Vectors from both backends are L2-normalized, which makes Chroma's cosine
distance equal to ``1 - dot(a, b)``.
"""

from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache
from typing import Protocol, runtime_checkable

from .config import Settings, get_settings

_TOKEN_RE = re.compile(r"[a-z0-9']+")


@runtime_checkable
class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    @property
    def name(self) -> str: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


class HashingEmbedder:
    """Deterministic hashed bag-of-words. Offline fallback, not for production."""

    def __init__(self, dimension: int = 384) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def name(self) -> str:
        return f"hash-{self._dimension}"

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        tokens = _TOKEN_RE.findall(text.lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        return _normalize(vector)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class SentenceTransformerEmbedder:
    """Local sentence-transformers model. Loaded lazily on first use."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model = None

    @property
    def name(self) -> str:
        return self._model_name

    def _ensure_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - env dependent
                raise RuntimeError(
                    "sentence-transformers is not installed. Run "
                    "`pip install -r backend/requirements-embeddings.txt`, or set "
                    "EMBEDDING_BACKEND=hash to run without it."
                ) from exc
            self._model = SentenceTransformer(self._model_name)
        return self._model

    @property
    def dimension(self) -> int:
        return int(self._ensure_model().get_sentence_embedding_dimension())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._ensure_model().encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
        return [[float(x) for x in row] for row in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_backend == "hash":
        return HashingEmbedder()
    return SentenceTransformerEmbedder(settings.embedding_model)


@lru_cache
def get_embedder() -> Embedder:
    return build_embedder(get_settings())
