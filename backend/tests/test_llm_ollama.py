"""Tests for the Ollama backend.

A real HTTP server is started on a free port and the client is pointed at it,
so the newline-delimited JSON parsing is genuinely exercised rather than mocked
away. No Ollama installation is needed.
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.config import Settings
from app.llm import OllamaError, OllamaModel

STREAM_LINES = [
    {"message": {"role": "assistant", "content": "Chunks "}, "done": False},
    {"message": {"role": "assistant", "content": "break on "}, "done": False},
    {"message": {"role": "assistant", "content": "meaning [1]."}, "done": False},
    {"message": {"role": "assistant", "content": ""}, "done": True},
]


class FakeOllama(BaseHTTPRequestHandler):
    mode = "stream"
    received: list[dict] = []

    def do_POST(self):  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        length = int(self.headers.get("Content-Length", 0))
        FakeOllama.received.append(json.loads(self.rfile.read(length) or b"{}"))

        if FakeOllama.mode == "error":
            self.send_response(500)
            self.end_headers()
            return

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()

        if FakeOllama.mode == "complete":
            body = {"message": {"content": "  a complete answer  "}, "done": True}
            self.wfile.write(json.dumps(body).encode() + b"\n")
            return

        for line in STREAM_LINES:
            self.wfile.write(json.dumps(line).encode() + b"\n")
            self.wfile.flush()

    def log_message(self, *args):  # silence the test output
        pass


@pytest.fixture
def ollama_server():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    server = HTTPServer(("127.0.0.1", port), FakeOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    FakeOllama.received = []
    FakeOllama.mode = "stream"
    yield f"http://127.0.0.1:{port}"
    server.shutdown()
    server.server_close()


def make_model(base_url: str, **overrides) -> OllamaModel:
    return OllamaModel(
        Settings(
            LLM_BACKEND="ollama",
            OLLAMA_BASE_URL=base_url,
            OLLAMA_MODEL="llama3.2:3b",
            OLLAMA_TIMEOUT=10.0,
            **overrides,
        )
    )


@pytest.mark.asyncio
async def test_stream_yields_each_delta(ollama_server):
    model = make_model(ollama_server)
    deltas = [
        d
        async for d in model.stream(system="sys", messages=[{"role": "user", "content": "q"}])
    ]
    assert deltas == ["Chunks ", "break on ", "meaning [1]."]
    assert "".join(deltas) == "Chunks break on meaning [1]."


@pytest.mark.asyncio
async def test_system_prompt_is_sent_as_the_first_message(ollama_server):
    model = make_model(ollama_server)
    [
        d
        async for d in model.stream(
            system="SYSTEM TEXT", messages=[{"role": "user", "content": "q"}]
        )
    ]

    sent = FakeOllama.received[-1]
    assert sent["messages"][0] == {"role": "system", "content": "SYSTEM TEXT"}
    assert sent["messages"][1] == {"role": "user", "content": "q"}
    assert sent["stream"] is True
    assert sent["model"] == "llama3.2:3b"


@pytest.mark.asyncio
async def test_complete_returns_stripped_text(ollama_server):
    FakeOllama.mode = "complete"
    model = make_model(ollama_server)
    assert await model.complete(system="s", messages=[{"role": "user", "content": "q"}]) == (
        "a complete answer"
    )
    assert FakeOllama.received[-1]["stream"] is False


@pytest.mark.asyncio
async def test_small_flag_selects_the_small_model(ollama_server):
    FakeOllama.mode = "complete"
    model = make_model(ollama_server, OLLAMA_SMALL_MODEL="tiny-model")
    await model.complete(system="s", messages=[{"role": "user", "content": "q"}], small=True)
    assert FakeOllama.received[-1]["model"] == "tiny-model"


@pytest.mark.asyncio
async def test_max_tokens_is_passed_through(ollama_server):
    model = make_model(ollama_server)
    [
        d
        async for d in model.stream(
            system="s", messages=[{"role": "user", "content": "q"}], max_tokens=77
        )
    ]
    assert FakeOllama.received[-1]["options"]["num_predict"] == 77


@pytest.mark.asyncio
async def test_a_server_error_explains_how_to_fix_it(ollama_server):
    FakeOllama.mode = "error"
    model = make_model(ollama_server)
    with pytest.raises(OllamaError) as caught:
        [
            d
            async for d in model.stream(
                system="s", messages=[{"role": "user", "content": "q"}]
            )
        ]
    assert "ollama.com" in str(caught.value)


@pytest.mark.asyncio
async def test_an_unreachable_server_explains_how_to_fix_it():
    # Port 1 is reserved and nothing listens on it.
    model = make_model("http://127.0.0.1:1")
    with pytest.raises(OllamaError) as caught:
        await model.complete(system="s", messages=[{"role": "user", "content": "q"}])
    assert "ollama pull" in str(caught.value)
