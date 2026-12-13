"""FastAPI application.

Chat is served as Server-Sent Events: a ``sources`` event up front so the UI can
render citations while the answer is still being written, then one ``token``
event per delta, then ``done``.

Every collaborator arrives through ``Depends`` so tests can swap in a temporary
store, a throwaway database and a fake model via ``dependency_overrides``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .config import Settings, get_settings
from .deps import get_agent, get_ingestion, get_memory, get_store
from .embeddings import Embedder, get_embedder
from .ingest import IngestionService
from .loaders import SUPPORTED_EXTENSIONS, UnsupportedFileType
from .memory import ConversationMemory
from .rag import RagAgent
from .schemas import (
    ChatRequest,
    ConversationOut,
    DocumentOut,
    HealthOut,
    IngestResultOut,
    IngestTextRequest,
    MessageOut,
    RenameRequest,
    SearchResultOut,
)
from .vectorstore import VectorStore

logger = logging.getLogger("rag_chatbox")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    if settings.llm_backend == "anthropic" and not settings.anthropic_api_key:
        logger.warning(
            "LLM_BACKEND=anthropic but ANTHROPIC_API_KEY is not set. Ingestion and "
            "search will work; chat returns 503 until a key is configured in .env."
        )
    elif settings.llm_backend == "ollama":
        logger.info(
            "Generating with Ollama (%s) at %s. Start it with `ollama serve`.",
            settings.ollama_model,
            settings.ollama_base_url,
        )
    yield


app = FastAPI(
    title="RAG-Chatbox",
    version="1.0.0",
    description="A retrieval-augmented chat agent with persistent conversation memory.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


# --------------------------------------------------------------------------
# Health
# --------------------------------------------------------------------------


@app.get("/api/health", response_model=HealthOut)
def health(
    store: VectorStore = Depends(get_store),
    embedder: Embedder = Depends(get_embedder),
    settings: Settings = Depends(get_settings),
) -> HealthOut:
    using_ollama = settings.llm_backend == "ollama"
    return HealthOut(
        status="ok",
        embedding_backend=settings.embedding_backend,
        embedding_model=embedder.name,
        llm_backend=settings.llm_backend,
        generation_model=settings.ollama_model if using_ollama else settings.anthropic_model,
        indexed_chunks=store.count(),
        documents=len(store.sources()),
        # Ollama needs no key, so it is always "configured".
        api_key_configured=using_ollama or bool(settings.anthropic_api_key),
    )


# --------------------------------------------------------------------------
# Conversations
# --------------------------------------------------------------------------


@app.get("/api/conversations", response_model=list[ConversationOut])
def list_conversations(
    memory: ConversationMemory = Depends(get_memory),
) -> list[ConversationOut]:
    return [ConversationOut(**vars(c)) for c in memory.list_conversations()]


@app.post(
    "/api/conversations",
    response_model=ConversationOut,
    status_code=status.HTTP_201_CREATED,
)
def create_conversation(
    memory: ConversationMemory = Depends(get_memory),
) -> ConversationOut:
    return ConversationOut(**vars(memory.create_conversation()))


@app.get("/api/conversations/{conversation_id}/messages", response_model=list[MessageOut])
def get_messages(
    conversation_id: str, memory: ConversationMemory = Depends(get_memory)
) -> list[MessageOut]:
    if memory.get_conversation(conversation_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return [MessageOut(**vars(m)) for m in memory.get_messages(conversation_id)]


@app.patch("/api/conversations/{conversation_id}", response_model=ConversationOut)
def rename_conversation(
    conversation_id: str,
    body: RenameRequest,
    memory: ConversationMemory = Depends(get_memory),
) -> ConversationOut:
    if not memory.rename_conversation(conversation_id, body.title):
        raise HTTPException(status_code=404, detail="Conversation not found")
    conversation = memory.get_conversation(conversation_id)
    assert conversation is not None
    return ConversationOut(**vars(conversation))


@app.delete("/api/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(
    conversation_id: str, memory: ConversationMemory = Depends(get_memory)
) -> None:
    if not memory.delete_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------


@app.post("/api/chat/stream")
async def chat_stream(
    body: ChatRequest,
    memory: ConversationMemory = Depends(get_memory),
    agent: RagAgent = Depends(get_agent),
) -> StreamingResponse:
    conversation_id = body.conversation_id
    if conversation_id is None:
        conversation_id = memory.create_conversation().id
    elif memory.get_conversation(conversation_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    async def event_stream() -> AsyncIterator[str]:
        yield _sse("start", {"conversation_id": conversation_id})
        try:
            async for event in agent.answer(conversation_id, body.message):
                yield _sse(event.type, event.data)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("chat stream failed")
            yield _sse("error", {"message": f"Unexpected server error: {exc}"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------


@app.get("/api/documents", response_model=list[DocumentOut])
def list_documents(store: VectorStore = Depends(get_store)) -> list[DocumentOut]:
    return [DocumentOut(**entry) for entry in store.sources()]


@app.post(
    "/api/documents/upload",
    response_model=IngestResultOut,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    ingestion: IngestionService = Depends(get_ingestion),
) -> IngestResultOut:
    filename = Path(file.filename or "upload.txt").name
    if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Supported file types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File larger than 20 MB")
    if not data:
        raise HTTPException(status_code=400, detail="File is empty")

    try:
        result = ingestion.ingest_bytes(filename, data)
    except UnsupportedFileType as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("ingestion failed for %s", filename)
        raise HTTPException(status_code=422, detail=f"Could not read file: {exc}") from exc

    return IngestResultOut(**vars(result))


@app.post("/api/documents/text", response_model=IngestResultOut, status_code=201)
def ingest_text(
    body: IngestTextRequest, ingestion: IngestionService = Depends(get_ingestion)
) -> IngestResultOut:
    return IngestResultOut(**vars(ingestion.ingest_text(body.text, source=body.source)))


@app.delete("/api/documents/{source}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(source: str, store: VectorStore = Depends(get_store)) -> None:
    if store.delete_source(source) == 0:
        raise HTTPException(status_code=404, detail="Document not found")


@app.get("/api/search", response_model=SearchResultOut)
def search(
    q: str,
    k: int | None = None,
    store: VectorStore = Depends(get_store),
    embedder: Embedder = Depends(get_embedder),
    settings: Settings = Depends(get_settings),
) -> SearchResultOut:
    """Retrieval without generation — the HTTP twin of scripts/search.py."""
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query is empty")
    chunks = store.query(
        embedder.embed_query(q),
        top_k=k or settings.top_k,
        max_distance=settings.max_distance,
    )
    return SearchResultOut(
        query=q,
        results=[
            {
                "source": c.source,
                "chunk_index": c.chunk_index,
                "score": round(c.score, 4),
                "text": c.text,
            }
            for c in chunks
        ],
    )


# --------------------------------------------------------------------------
# Serve the built frontend, when one exists
# --------------------------------------------------------------------------

_frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _frontend_dist.is_dir():  # pragma: no cover - depends on the build step
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=_frontend_dist, html=True), name="frontend")
