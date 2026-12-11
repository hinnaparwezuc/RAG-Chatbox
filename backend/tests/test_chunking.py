from __future__ import annotations

import pytest

from app.chunking import chunk_text, normalize


def test_empty_text_produces_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\n  ") == []


def test_short_text_is_one_chunk():
    chunks = chunk_text("A single short paragraph.", chunk_size=200, chunk_overlap=20)
    assert len(chunks) == 1
    assert chunks[0].text == "A single short paragraph."
    assert chunks[0].index == 0


def test_every_chunk_respects_the_size_budget():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(20))
    chunks = chunk_text(text, chunk_size=400, chunk_overlap=60)
    assert len(chunks) > 1
    assert all(len(c.text) <= 400 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_a_paragraph_longer_than_the_budget_is_split():
    text = "word " * 500
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 for c in chunks)


def test_overlap_carries_context_between_chunks():
    paragraphs = "\n\n".join(f"Fact number {i} is recorded here." for i in range(40))
    chunks = chunk_text(paragraphs, chunk_size=300, chunk_overlap=100)
    assert len(chunks) > 2
    # The tail of chunk n should reappear at the head of chunk n+1.
    overlapping = sum(
        1
        for a, b in zip(chunks, chunks[1:], strict=False)
        if any(word and word in b.text for word in a.text[-60:].split("\n\n")[-1:])
    )
    assert overlapping > 0


def test_no_content_is_lost():
    text = "\n\n".join(f"Unique token ZZ{i} appears once." for i in range(30))
    chunks = chunk_text(text, chunk_size=250, chunk_overlap=40)
    joined = " ".join(c.text for c in chunks)
    for i in range(30):
        assert f"ZZ{i}" in joined


def test_normalize_collapses_whitespace():
    assert normalize("a    b\t\tc") == "a b c"
    assert normalize("one\n\n\n\n\ntwo") == "one\n\ntwo"


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=100, chunk_overlap=100)
