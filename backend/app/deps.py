"""Singleton wiring.

Each collaborator is built once per process and cached. ``build_agent`` takes
everything explicitly so tests can assemble the same object graph with fakes,
and the FastAPI routes depend on these functions so they can be overridden.
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import HTTPException

from .config import Settings, get_settings
from .embeddings import Embedder, get_embedder
from .ingest import IngestionService
from .llm import ClaudeModel, LanguageModel, OllamaModel
from .memory import ConversationMemory
from .rag import RagAgent
from .vectorstore import VectorStore


@lru_cache
def get_store() -> VectorStore:
    settings = get_settings()
    settings.ensure_dirs()
    return VectorStore(settings.chroma_dir)


@lru_cache
def get_memory() -> ConversationMemory:
    return ConversationMemory(get_settings().sqlite_path)


@lru_cache
def get_model() -> LanguageModel:
    settings = get_settings()
    if settings.llm_backend == "ollama":
        return OllamaModel(settings)
    return ClaudeModel(settings)


@lru_cache
def get_ingestion() -> IngestionService:
    return IngestionService(get_store(), get_embedder(), get_settings())


def build_agent(
    store: VectorStore,
    embedder: Embedder,
    memory: ConversationMemory,
    model: LanguageModel,
    settings: Settings,
) -> RagAgent:
    return RagAgent(store, embedder, memory, model, settings)


@lru_cache
def _cached_agent() -> RagAgent:
    return build_agent(get_store(), get_embedder(), get_memory(), get_model(), get_settings())


def get_agent() -> RagAgent:
    """The agent, or a 503 when no API key is configured.

    Ingestion and search work without a key; only generation needs one, so the
    failure is reported per request rather than crashing the server at startup.
    """
    try:
        return _cached_agent()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
