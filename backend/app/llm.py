"""Language model backends.

Two implementations behind one protocol, mirroring ``app.embeddings``:

* ``OllamaModel`` — the default. Runs a model on this machine through Ollama,
  so generation is free, offline, and needs no account. Pair it with the local
  embedding model and the whole project runs with no API of any kind.
* ``ClaudeModel`` — the Anthropic API. Better answers, costs money per request.

``complete`` and ``stream`` are the only two things the agent needs, which is
what lets tests substitute a fake and run the whole loop with no network.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Protocol

from .config import Settings


class LanguageModel(Protocol):
    async def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        small: bool = False,
    ) -> str: ...

    def stream(
        self,
        *,
        system: str,
        messages: list[dict[str, str]],
        max_tokens: int = 1600,
    ) -> AsyncIterator[str]: ...


class OllamaError(RuntimeError):
    pass


class OllamaModel:
    """Talks to a model running locally through Ollama.

    Ollama streams newline-delimited JSON rather than Server-Sent Events, so
    each line is a complete object: ``{"message": {"content": "..."}, "done":
    false}``. The final line has ``done: true`` and no new text.
    """

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.ollama_base_url.rstrip("/")
        self._model = settings.ollama_model
        self._small_model = settings.ollama_small_model
        self._timeout = settings.ollama_timeout

    def _payload(
        self,
        system: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        model: str,
        stream: bool,
    ) -> dict:
        return {
            "model": model,
            "messages": [{"role": "system", "content": system}, *messages],
            "stream": stream,
            "options": {"num_predict": max_tokens},
        }

    @staticmethod
    def _unreachable(exc: Exception) -> OllamaError:
        return OllamaError(
            "Could not reach Ollama. Install it from https://ollama.com, then run "
            "`ollama serve` and `ollama pull llama3.2:3b`. "
            f"Original error: {exc}"
        )

    async def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        small: bool = False,
    ) -> str:
        import httpx

        model = self._small_model if small else self._model
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/api/chat",
                    json=self._payload(system, messages, max_tokens, model, False),
                )
                response.raise_for_status()
                body = response.json()
        except httpx.HTTPError as exc:
            raise self._unreachable(exc) from exc
        return (body.get("message") or {}).get("content", "").strip()

    async def stream(
        self,
        *,
        system: str,
        messages: list[dict[str, str]],
        max_tokens: int = 1600,
    ) -> AsyncIterator[str]:
        import httpx

        try:
            async with (
                httpx.AsyncClient(timeout=self._timeout) as client,
                client.stream(
                    "POST",
                    f"{self._base_url}/api/chat",
                    json=self._payload(system, messages, max_tokens, self._model, True),
                ) as response,
            ):
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except ValueError:
                        continue
                    if chunk.get("error"):
                        raise OllamaError(str(chunk["error"]))
                    delta = (chunk.get("message") or {}).get("content", "")
                    if delta:
                        yield delta
                    if chunk.get("done"):
                        return
        except httpx.HTTPError as exc:
            raise self._unreachable(exc) from exc


class ClaudeModel:
    """Talks to the Anthropic API.

    Two models are used. The main one writes answers. A smaller, cheaper one
    handles the two background jobs — rewriting follow-up questions and naming
    conversations — which are short, structured, and not worth the larger model.
    """

    def __init__(self, settings: Settings) -> None:
        if not settings.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        import anthropic

        self._client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
        self._model = settings.anthropic_model
        self._small_model = settings.anthropic_small_model

    async def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        small: bool = False,
    ) -> str:
        response = await self._client.messages.create(
            model=self._small_model if small else self._model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        )
        return "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        ).strip()

    async def stream(
        self,
        *,
        system: str,
        messages: list[dict[str, str]],
        max_tokens: int = 1600,
    ) -> AsyncIterator[str]:
        async with self._client.messages.stream(
            model=self._model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        ) as stream:
            async for delta in stream.text_stream:
                yield delta
