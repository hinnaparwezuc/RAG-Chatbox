from __future__ import annotations

import pytest

from app.loaders import UnsupportedFileType, load_bytes
from app.vectorstore import chunk_id


def test_ingest_then_retrieve(ingestion, store, embedder):
    ingestion.ingest_text(
        "Chromadb stores vector embeddings on local disk and persists them.",
        source="vectors.md",
    )
    ingestion.ingest_text(
        "Sourdough starter needs flour, water and a warm kitchen shelf.",
        source="bread.md",
    )

    hits = store.query(embedder.embed_query("sourdough starter flour water"), top_k=2)
    assert hits
    assert hits[0].source == "bread.md"
    assert 0.0 <= hits[0].score <= 1.0


def test_reingesting_unchanged_content_adds_nothing(ingestion, store):
    text = "A stable paragraph that will not change between runs."
    first = ingestion.ingest_text(text, source="stable.md")
    assert first.chunks_added > 0
    assert first.chunks_skipped == 0
    count_after_first = store.count()

    second = ingestion.ingest_text(text, source="stable.md")
    assert second.chunks_added == 0
    assert second.chunks_skipped == first.chunks_added
    assert store.count() == count_after_first


def test_metadata_is_attached(ingestion, store):
    ingestion.ingest_text("Metadata check paragraph.", source="meta.md")
    entry = next(e for e in store.sources() if e["source"] == "meta.md")
    assert entry["chunks"] == 1
    assert entry["ingested_at"]


def test_delete_source_removes_only_that_document(ingestion, store):
    ingestion.ingest_text("Document one content here.", source="one.md")
    ingestion.ingest_text("Document two content here.", source="two.md")
    assert store.delete_source("one.md") == 1
    assert [e["source"] for e in store.sources()] == ["two.md"]


def test_distance_threshold_filters_unrelated_chunks(ingestion, store, embedder):
    ingestion.ingest_text("Quarterly revenue grew in the northern region.", source="q.md")
    unrelated = store.query(
        embedder.embed_query("zzzz qqqq xxxx completely unrelated tokens"),
        top_k=3,
        max_distance=0.1,
    )
    assert unrelated == []


def test_empty_store_returns_no_hits(store, embedder):
    assert store.query(embedder.embed_query("anything"), top_k=3) == []


def test_chunk_ids_are_content_addressed():
    assert chunk_id("a.md", 0, "same") == chunk_id("a.md", 0, "same")
    assert chunk_id("a.md", 0, "same") != chunk_id("a.md", 0, "different")
    assert chunk_id("a.md", 0, "same") != chunk_id("b.md", 0, "same")


def test_loader_reads_markdown_and_rejects_unknown_types():
    doc = load_bytes("notes.md", b"# Heading\n\nBody text.")
    assert "Body text." in doc.text
    assert doc.metadata["file_type"] == "md"

    with pytest.raises(UnsupportedFileType):
        load_bytes("archive.zip", b"PK\x03\x04")


def test_loader_strips_html_scripts():
    html = b"<html><title>T</title><body><p>Keep</p><script>drop()</script></body></html>"
    doc = load_bytes("page.html", html)
    assert "Keep" in doc.text
    assert "drop()" not in doc.text
    assert doc.metadata["title"] == "T"
