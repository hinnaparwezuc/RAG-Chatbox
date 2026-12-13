"""Shared fixtures.

Every fixture is built against a temporary directory, so tests never touch the
real index in ``data/`` and each test starts from an empty store.

Two things are faked. The hash embedding backend needs no model download, which
keeps the suite fast and lets CI run without installing torch. ``FakeModel``
stands in for Claude, so the whole agent loop is tested with no API key, no
network, and deterministic output.
"""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.embeddings import HashingEmbedder  # noqa: E402
from app.ingest import IngestionService  # noqa: E402
from app.memory import ConversationMemory  # noqa: E402
from app.rag import RagAgent  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402


class FakeModel:
    """Records what it was asked, and replays canned responses.

    Distinguishes the rewrite call from the title call by inspecting the system
    prompt, which is how the real agent distinguishes them too.
    """

    def __init__(self, reply: str = "Grounded answer [1].") -> None:
        self.reply = reply
        self.completions: list[dict] = []
        self.stream_calls: list[dict] = []
        self.rewrite_reply = "rewritten standalone query"

    async def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        max_tokens: int = 512,
        small: bool = False,
    ) -> str:
        self.completions.append({"system": system, "messages": messages, "small": small})
        if "standalone search query" in system:
            return self.rewrite_reply
        return "Fake Title Here"

    async def stream(
        self, *, system: str, messages: list[dict], max_tokens: int = 1600
    ) -> AsyncIterator[str]:
        self.stream_calls.append({"system": system, "messages": messages})
        for word in self.reply.split(" "):
            yield word + " "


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


@pytest.fixture
def model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def agent(store, embedder, memory, model, settings) -> RagAgent:
    return RagAgent(store, embedder, memory, model, settings)
