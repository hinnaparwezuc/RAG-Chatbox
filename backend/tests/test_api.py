from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.deps import get_agent, get_ingestion, get_memory, get_store
from app.embeddings import get_embedder
from app.main import app


@pytest.fixture
def client(store, memory, ingestion, agent, embedder, settings):
    app.dependency_overrides = {
        get_store: lambda: store,
        get_memory: lambda: memory,
        get_ingestion: lambda: ingestion,
        get_agent: lambda: agent,
        get_embedder: lambda: embedder,
        get_settings: lambda: settings,
    }
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides = {}


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in text.strip().split("\n\n"):
        name = payload = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                payload = json.loads(line[6:])
        if name is not None:
            events.append((name, payload or {}))
    return events


def test_health_reports_index_state(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["embedding_backend"] == "hash"
    assert body["indexed_chunks"] == 0
    assert body["api_key_configured"] is True


def test_conversation_crud(client):
    created = client.post("/api/conversations")
    assert created.status_code == 201
    conversation_id = created.json()["id"]

    assert [c["id"] for c in client.get("/api/conversations").json()] == [conversation_id]

    renamed = client.patch(
        f"/api/conversations/{conversation_id}", json={"title": "My thread"}
    )
    assert renamed.json()["title"] == "My thread"

    assert client.delete(f"/api/conversations/{conversation_id}").status_code == 204
    assert client.get("/api/conversations").json() == []
    assert client.delete(f"/api/conversations/{conversation_id}").status_code == 404


def test_messages_of_unknown_conversation_is_404(client):
    assert client.get("/api/conversations/nope/messages").status_code == 404


def test_ingest_text_then_list_and_delete(client):
    response = client.post(
        "/api/documents/text",
        json={"text": "Pumps move fluid through the system.", "source": "pumps.md"},
    )
    assert response.status_code == 201
    assert response.json()["chunks_added"] == 1

    assert client.get("/api/documents").json()[0]["source"] == "pumps.md"

    assert client.delete("/api/documents/pumps.md").status_code == 204
    assert client.get("/api/documents").json() == []
    assert client.delete("/api/documents/pumps.md").status_code == 404


def test_upload_markdown_file(client):
    files = {"file": ("handbook.md", b"# Handbook\n\nRules live here.", "text/markdown")}
    response = client.post("/api/documents/upload", files=files)
    assert response.status_code == 201
    assert response.json()["source"] == "handbook.md"


def test_upload_rejects_unsupported_and_empty_files(client):
    bad_type = client.post(
        "/api/documents/upload",
        files={"file": ("a.zip", b"PK\x03\x04", "application/zip")},
    )
    assert bad_type.status_code == 415

    empty = client.post(
        "/api/documents/upload", files={"file": ("a.md", b"", "text/markdown")}
    )
    assert empty.status_code == 400


def test_search_endpoint_returns_scored_chunks(client):
    client.post(
        "/api/documents/text",
        json={"text": "Turbine blades are inspected every quarter.", "source": "t.md"},
    )
    body = client.get("/api/search", params={"q": "turbine blade inspection"}).json()
    assert body["query"] == "turbine blade inspection"
    assert body["results"][0]["source"] == "t.md"
    assert 0.0 <= body["results"][0]["score"] <= 1.0

    assert client.get("/api/search", params={"q": "  "}).status_code == 400


def test_chat_stream_creates_a_conversation_and_streams_events(client):
    client.post(
        "/api/documents/text",
        json={"text": "The agent streams tokens over SSE.", "source": "sse.md"},
    )

    response = client.post("/api/chat/stream", json={"message": "How does it stream?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = parse_sse(response.text)
    names = [name for name, _ in events]

    assert names[0] == "start"
    assert "sources" in names
    assert "token" in names
    assert names[-1] == "done"

    conversation_id = events[0][1]["conversation_id"]
    messages = client.get(f"/api/conversations/{conversation_id}/messages").json()
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["sources"][0]["source"] == "sse.md"


def test_chat_stream_remembers_across_requests(client):
    client.post(
        "/api/documents/text",
        json={"text": "Alpha and beta are the two frameworks.", "source": "f.md"},
    )
    first = client.post("/api/chat/stream", json={"message": "Compare alpha and beta"})
    conversation_id = parse_sse(first.text)[0][1]["conversation_id"]

    second = client.post(
        "/api/chat/stream",
        json={"message": "what about the second?", "conversation_id": conversation_id},
    )
    assert second.status_code == 200

    messages = client.get(f"/api/conversations/{conversation_id}/messages").json()
    assert len(messages) == 4
    assert messages[2]["content"] == "what about the second?"


def test_chat_stream_rejects_unknown_conversation_and_empty_message(client):
    assert (
        client.post(
            "/api/chat/stream", json={"message": "hi", "conversation_id": "missing"}
        ).status_code
        == 404
    )
    assert client.post("/api/chat/stream", json={"message": ""}).status_code == 422
