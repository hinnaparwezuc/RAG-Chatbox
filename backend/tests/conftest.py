"""Shared fixtures.

Every fixture is built against a temporary directory, so tests never touch the
real index in ``data/`` and each test starts from an empty store.

The hash embedding backend is used throughout: it needs no model download, which
keeps the suite fast enough to run on every save and lets CI work without
installing torch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.embeddings import HashingEmbedder  # noqa: E402
from app.ingest import IngestionService  # noqa: E402
from app.memory import ConversationMemory  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        ANTHROPIC_API_KEY="test-key",
        EMBEDDING_BACKEND="hash",
        DATA_DIR=tmp_path,
        CHUNK_SIZE=300,
        CHUNK_OVERLAP=50,
        TOP_K=3,
        MAX_DISTANCE=1.5,
        HISTORY_WINDOW=6,
    )


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def store(settings: Settings) -> VectorStore:
    settings.ensure_dirs()
    return VectorStore(settings.chroma_dir)


@pytest.fixture
def ingestion(store, embedder, settings) -> IngestionService:
    return IngestionService(store, embedder, settings)


@pytest.fixture
def memory(settings: Settings) -> ConversationMemory:
    return ConversationMemory(settings.sqlite_path)
