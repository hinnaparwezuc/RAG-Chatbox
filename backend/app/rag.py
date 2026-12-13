"""The agent loop — where retrieval and memory meet.

One turn, in order:

1. Read the recent conversation window out of SQLite.
2. If there is history, rewrite the question into a standalone search query.
   This is the step that makes memory and retrieval work together instead of
   against each other: "what about the second one?" is useless as an embedding
   query, and the rewritten form is not.
3. Embed that query and retrieve the top-k passages, dropping anything past the
   distance threshold so an unrelated question gets an honest "not in your
   documents" instead of the least-bad match.
4. Stream an answer, with the passages numbered for citation and the history
   replayed as real turns.
5. Persist both messages, so the next turn can do step 1.

Events are yielded as they happen rather than returned at the end, so the UI can
render citations while the answer is still being written.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from .config import Settings
from .embeddings import Embedder
from .llm import LanguageModel
from .memory import ConversationMemory
from .prompts import ANSWER_SYSTEM, NO_CONTEXT_SYSTEM, REWRITE_SYSTEM, TITLE_SYSTEM
from .vectorstore import RetrievedChunk, VectorStore

MAX_REWRITE_CHARS = 400
EXCERPT_CHARS = 320


@dataclass
class AgentEvent:
    type: str  # "sources" | "token" | "done" | "error"
    data: dict[str, Any]


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Number the passages so the model has something concrete to cite."""
    blocks = []
    for position, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{position}] source: {chunk.source} (chunk {chunk.chunk_index})\n{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def serialize_sources(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "n": position,
            "source": chunk.source,
            "chunk_index": chunk.chunk_index,
            "score": round(chunk.score, 4),
            "excerpt": chunk.text[:EXCERPT_CHARS].strip(),
        }
        for position, chunk in enumerate(chunks, start=1)
    ]


class RagAgent:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        memory: ConversationMemory,
        model: LanguageModel,
        settings: Settings,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._memory = memory
        self._model = model
        self._settings = settings

    async def _standalone_query(self, question: str, history: list[dict[str, str]]) -> str:
        """Resolve references to earlier turns so the query can stand alone."""
        if not history:
            return question

        transcript = "\n".join(
            f"{turn['role']}: {turn['content'][:500]}" for turn in history[-6:]
        )
        try:
            rewritten = await self._model.complete(
                system=REWRITE_SYSTEM,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Conversation so far:\n{transcript}\n\n"
                            f"Latest message: {question}\n\nStandalone query:"
                        ),
                    }
                ],
                max_tokens=200,
                small=True,
            )
        except Exception:
            # Rewriting is an optimisation, never a hard dependency. A failure
            # here should degrade retrieval, not break the turn.
            return question

        rewritten = rewritten.strip().strip('"')
        if not rewritten or len(rewritten) > MAX_REWRITE_CHARS:
            return question
        return rewritten

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        embedding = self._embedder.embed_query(query)
        return self._store.query(
            embedding,
            top_k=self._settings.top_k,
            max_distance=self._settings.max_distance,
        )

    async def answer(self, conversation_id: str, question: str) -> AsyncIterator[AgentEvent]:
        question = question.strip()
        if not question:
            yield AgentEvent("error", {"message": "Question is empty."})
            return
        if self._memory.get_conversation(conversation_id) is None:
            yield AgentEvent("error", {"message": "Unknown conversation."})
            return

        # Read history before writing this turn, so the question is not in it.
        history = self._memory.recent_turns(
            conversation_id, limit=self._settings.history_window
        )
        self._memory.append_message(conversation_id, "user", question)

        search_query = await self._standalone_query(question, history)
        chunks = self.retrieve(search_query)
        sources = serialize_sources(chunks)

        yield AgentEvent("sources", {"sources": sources, "search_query": search_query})

        system = (
            ANSWER_SYSTEM.format(context=format_context(chunks))
            if chunks
            else NO_CONTEXT_SYSTEM
        )
        messages = [*history, {"role": "user", "content": question}]

        parts: list[str] = []
        try:
            async for delta in self._model.stream(
                system=system,
                messages=messages,
                max_tokens=self._settings.max_output_tokens,
            ):
                parts.append(delta)
                yield AgentEvent("token", {"text": delta})
        except Exception as exc:  # pragma: no cover - network dependent
            message = f"The model call failed: {exc}"
            self._memory.append_message(conversation_id, "assistant", message)
            yield AgentEvent("error", {"message": message})
            return

        answer_text = "".join(parts).strip()
        self._memory.append_message(conversation_id, "assistant", answer_text, sources=sources)

        title = await self._maybe_title(conversation_id, question, answer_text)
        yield AgentEvent("done", {"title": title, "retrieved": len(chunks)})

    async def _maybe_title(
        self, conversation_id: str, question: str, answer: str
    ) -> str | None:
        """Name a conversation after its first exchange, and never again."""
        conversation = self._memory.get_conversation(conversation_id)
        if conversation is None or conversation.message_count > 2:
            return None
        try:
            title = await self._model.complete(
                system=TITLE_SYSTEM,
                messages=[{"role": "user", "content": f"Q: {question}\n\nA: {answer[:600]}"}],
                max_tokens=40,
                small=True,
            )
        except Exception:
            return None

        title = title.strip().strip('"').strip(".")
        if not title:
            return None
        self._memory.rename_conversation(conversation_id, title)
        return title
