"""Request and response models for the HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None


class SourceOut(BaseModel):
    n: int
    source: str
    chunk_index: int
    score: float
    excerpt: str


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    created_at: str
    sources: list[SourceOut] = Field(default_factory=list)


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class IngestTextRequest(BaseModel):
    text: str = Field(min_length=1)
    source: str = Field(min_length=1, max_length=200)


class IngestResultOut(BaseModel):
    source: str
    chunks_added: int
    chunks_skipped: int
    characters: int


class DocumentOut(BaseModel):
    source: str
    chunks: int
    file_type: str = ""
    ingested_at: str = ""


class HealthOut(BaseModel):
    status: str
    embedding_backend: str
    embedding_model: str
    llm_backend: str
    generation_model: str
    indexed_chunks: int
    documents: int
    api_key_configured: bool


class SearchResultOut(BaseModel):
    query: str
    results: list[dict[str, Any]]
