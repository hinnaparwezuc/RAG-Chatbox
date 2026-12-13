from __future__ import annotations

import pytest

from app.rag import format_context, serialize_sources


async def collect(agent, conversation_id: str, question: str):
    return [event async for event in agent.answer(conversation_id, question)]


@pytest.mark.asyncio
async def test_answer_emits_sources_then_tokens_then_done(agent, ingestion, memory):
    ingestion.ingest_text(
        "The retrieval threshold is configured with the MAX_DISTANCE variable.",
        source="config.md",
    )
    conversation = memory.create_conversation()

    events = await collect(agent, conversation.id, "How is the retrieval threshold set?")
    types = [e.type for e in events]

    assert types[0] == "sources"
    assert "token" in types
    assert types[-1] == "done"
    assert events[0].data["sources"][0]["source"] == "config.md"


@pytest.mark.asyncio
async def test_sources_arrive_before_any_token(agent, ingestion, memory):
    """The UI renders citations while the answer is still streaming."""
    ingestion.ingest_text("Ordering matters for the interface.", source="ui.md")
    conversation = memory.create_conversation()

    events = await collect(agent, conversation.id, "Why does ordering matter?")
    first_token = next(i for i, e in enumerate(events) if e.type == "token")
    first_sources = next(i for i, e in enumerate(events) if e.type == "sources")
    assert first_sources < first_token


@pytest.mark.asyncio
async def test_both_messages_are_persisted_with_sources(agent, ingestion, memory):
    ingestion.ingest_text("Persisted retrieval content about widgets.", source="w.md")
    conversation = memory.create_conversation()

    await collect(agent, conversation.id, "Tell me about widgets")

    messages = memory.get_messages(conversation.id)
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[0].content == "Tell me about widgets"
    assert messages[1].content.startswith("Grounded answer")
    assert messages[1].sources[0]["source"] == "w.md"


@pytest.mark.asyncio
async def test_history_is_replayed_to_the_model(agent, ingestion, memory, model):
    ingestion.ingest_text("Content about alpha and beta frameworks.", source="f.md")
    conversation = memory.create_conversation()

    await collect(agent, conversation.id, "Compare alpha and beta")
    await collect(agent, conversation.id, "What about the second one?")

    last_messages = model.stream_calls[-1]["messages"]
    contents = [m["content"] for m in last_messages]
    assert "Compare alpha and beta" in contents
    assert contents[-1] == "What about the second one?"
    assert len(last_messages) >= 3


@pytest.mark.asyncio
async def test_the_current_question_is_not_duplicated_in_history(
    agent, ingestion, memory, model
):
    ingestion.ingest_text("Some indexed content.", source="s.md")
    conversation = memory.create_conversation()

    await collect(agent, conversation.id, "only question")
    contents = [m["content"] for m in model.stream_calls[-1]["messages"]]
    assert contents.count("only question") == 1


@pytest.mark.asyncio
async def test_follow_up_question_is_rewritten_for_search(agent, ingestion, memory, model):
    ingestion.ingest_text("Content about alpha and beta frameworks.", source="f.md")
    conversation = memory.create_conversation()

    first = await collect(agent, conversation.id, "Compare alpha and beta")
    # No history on the first turn, so the question is used verbatim.
    assert first[0].data["search_query"] == "Compare alpha and beta"

    second = await collect(agent, conversation.id, "and the second one?")
    assert second[0].data["search_query"] == model.rewrite_reply


@pytest.mark.asyncio
async def test_rewrite_failure_falls_back_to_the_raw_question(agent, ingestion, memory, model):
    ingestion.ingest_text("Some indexed content.", source="s.md")
    conversation = memory.create_conversation()
    await collect(agent, conversation.id, "first question")

    async def boom(**kwargs):
        raise RuntimeError("rewrite service down")

    model.complete = boom
    events = await collect(agent, conversation.id, "follow up question")
    assert events[0].data["search_query"] == "follow up question"
    assert events[-1].type == "done"


@pytest.mark.asyncio
async def test_an_overlong_rewrite_is_discarded(agent, ingestion, memory, model):
    ingestion.ingest_text("Some indexed content.", source="s.md")
    conversation = memory.create_conversation()
    await collect(agent, conversation.id, "first question")

    model.rewrite_reply = "x" * 500
    events = await collect(agent, conversation.id, "second question")
    assert events[0].data["search_query"] == "second question"


@pytest.mark.asyncio
async def test_no_matching_documents_still_answers(agent, memory, model):
    conversation = memory.create_conversation()
    events = await collect(agent, conversation.id, "anything at all")

    assert events[0].data["sources"] == []
    assert events[-1].data["retrieved"] == 0
    assert "no documents" in model.stream_calls[-1]["system"].lower()


@pytest.mark.asyncio
async def test_empty_and_unknown_inputs_produce_errors(agent, memory):
    conversation = memory.create_conversation()
    assert (await collect(agent, conversation.id, "   "))[0].type == "error"
    assert (await collect(agent, "no-such-id", "hello"))[0].type == "error"


@pytest.mark.asyncio
async def test_first_exchange_sets_a_title_and_later_ones_do_not(agent, ingestion, memory):
    ingestion.ingest_text("Titling content.", source="t.md")
    conversation = memory.create_conversation()

    events = await collect(agent, conversation.id, "What is this about?")
    assert events[-1].data["title"] == "Fake Title Here"
    assert memory.get_conversation(conversation.id).title == "Fake Title Here"

    events = await collect(agent, conversation.id, "And more?")
    assert events[-1].data["title"] is None


@pytest.mark.asyncio
async def test_the_rewrite_uses_the_small_model(agent, ingestion, memory, model):
    ingestion.ingest_text("Content.", source="c.md")
    conversation = memory.create_conversation()
    await collect(agent, conversation.id, "first")
    await collect(agent, conversation.id, "second")

    rewrites = [c for c in model.completions if "standalone search query" in c["system"]]
    assert rewrites
    assert all(c["small"] for c in rewrites)


def test_context_blocks_are_numbered_for_citation(ingestion, agent):
    ingestion.ingest_text("Numbered citation content about pumps.", source="p.md")
    chunks = agent.retrieve("pumps")

    assert format_context(chunks).startswith("[1] source: p.md")

    sources = serialize_sources(chunks)
    assert sources[0]["n"] == 1
    assert sources[0]["excerpt"]
