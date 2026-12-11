from __future__ import annotations

import pytest

from app.memory import ConversationMemory


def test_conversation_round_trip(memory: ConversationMemory):
    conversation = memory.create_conversation()
    memory.append_message(conversation.id, "user", "What is in the docs?")
    memory.append_message(
        conversation.id,
        "assistant",
        "Quite a lot [1].",
        sources=[{"n": 1, "source": "a.md", "chunk_index": 0, "score": 0.9, "excerpt": "x"}],
    )

    messages = memory.get_messages(conversation.id)
    assert [m.role for m in messages] == ["user", "assistant"]
    assert messages[1].sources[0]["source"] == "a.md"


def test_memory_survives_a_new_instance(settings):
    first = ConversationMemory(settings.sqlite_path)
    conversation = first.create_conversation("Persisted")
    first.append_message(conversation.id, "user", "remember this")

    second = ConversationMemory(settings.sqlite_path)
    assert [c.title for c in second.list_conversations()] == ["Persisted"]
    assert second.get_messages(conversation.id)[0].content == "remember this"


def test_messages_keep_insertion_order_within_one_second(memory: ConversationMemory):
    """Ordering must not depend on timestamps, which tie at this speed."""
    conversation = memory.create_conversation()
    for i in range(10):
        memory.append_message(conversation.id, "user", f"q{i}")
        memory.append_message(conversation.id, "assistant", f"a{i}")

    contents = [m.content for m in memory.get_messages(conversation.id)]
    expected = [c for i in range(10) for c in (f"q{i}", f"a{i}")]
    assert contents == expected


def test_recent_turns_returns_the_window_oldest_first(memory: ConversationMemory):
    conversation = memory.create_conversation()
    for i in range(10):
        memory.append_message(conversation.id, "user", f"q{i}")
        memory.append_message(conversation.id, "assistant", f"a{i}")

    turns = memory.recent_turns(conversation.id, limit=4)
    assert [t["content"] for t in turns] == ["q8", "a8", "q9", "a9"]
    assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant"]


def test_recent_turns_on_a_short_conversation(memory: ConversationMemory):
    conversation = memory.create_conversation()
    memory.append_message(conversation.id, "user", "only one")
    assert memory.recent_turns(conversation.id, limit=12) == [
        {"role": "user", "content": "only one"}
    ]


def test_message_count_is_reported(memory: ConversationMemory):
    conversation = memory.create_conversation()
    for i in range(5):
        memory.append_message(conversation.id, "user", f"m{i}")
    assert memory.get_conversation(conversation.id).message_count == 5


def test_rename_and_delete(memory: ConversationMemory):
    conversation = memory.create_conversation()
    assert memory.rename_conversation(conversation.id, "Renamed") is True
    assert memory.get_conversation(conversation.id).title == "Renamed"

    assert memory.delete_conversation(conversation.id) is True
    assert memory.get_conversation(conversation.id) is None
    assert memory.delete_conversation(conversation.id) is False


def test_deleting_a_conversation_removes_its_messages(memory: ConversationMemory):
    conversation = memory.create_conversation()
    memory.append_message(conversation.id, "user", "doomed")
    memory.delete_conversation(conversation.id)
    assert memory.get_messages(conversation.id) == []


def test_conversations_are_listed_most_recent_first(memory: ConversationMemory):
    older = memory.create_conversation("Older")
    newer = memory.create_conversation("Newer")
    memory.append_message(newer.id, "user", "ping")

    listed = [c.id for c in memory.list_conversations()]
    assert listed[0] == newer.id
    assert older.id in listed


def test_unknown_conversation_and_bad_role_are_rejected(memory: ConversationMemory):
    with pytest.raises(KeyError):
        memory.append_message("does-not-exist", "user", "hi")

    conversation = memory.create_conversation()
    with pytest.raises(ValueError):
        memory.append_message(conversation.id, "system", "hi")
