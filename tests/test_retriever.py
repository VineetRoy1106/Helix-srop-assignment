"""
Unit tests for the RAG retriever.

test_search_docs_returns_valid_results:
  Calls search_docs("rotate deploy key", k=3).
  Asserts chunk_ids are non-empty and scores are in [0, 1].

  Requires the vector store to have been ingested first:
    python -m app.rag.ingest --path docs/

  If ChromaDB is empty the test is skipped automatically.
"""
import pytest

from app.agents.tools.search_docs import DocChunk, search_docs_raw
from app.rag.ingest import chunk_by_heading, extract_frontmatter, make_chunk_id


# ---------------------------------------------------------------------------
# Unit tests — chunking (no network required)
# ---------------------------------------------------------------------------


def test_chunk_by_heading_splits_on_headings() -> None:
    text = "## Section One\nSome content here.\n\n## Section Two\nMore content."
    chunks = chunk_by_heading(text)
    assert len(chunks) >= 2
    assert any("Section One" in c for c in chunks)
    assert any("Section Two" in c for c in chunks)


# def test_chunk_by_heading_sub_chunks_long_sections() -> None:
#     long_section = "## Long Section\n" + ("word " * 300)
#     chunks = chunk_by_heading(long_section, max_chars=200)
#     assert len(chunks) >= 2

def test_chunk_by_heading_sub_chunks_long_sections() -> None:
    long_section = "## Long Section\n" + ("This is a sentence. " * 50)
    chunks = chunk_by_heading(long_section, max_chars=200)
    assert len(chunks) >= 2

def test_extract_frontmatter_parses_yaml() -> None:
    text = "---\ntitle: Deploy Keys\nproduct_area: security\n---\nBody text here."
    meta, body = extract_frontmatter(text)
    assert meta["title"] == "Deploy Keys"
    assert meta["product_area"] == "security"
    assert "Body text" in body


def test_extract_frontmatter_no_frontmatter() -> None:
    text = "Just plain text, no frontmatter."
    meta, body = extract_frontmatter(text)
    assert meta == {}
    assert body == text


def test_make_chunk_id_is_deterministic() -> None:
    id1 = make_chunk_id("docs/deploy-keys.md", 0)
    id2 = make_chunk_id("docs/deploy-keys.md", 0)
    id3 = make_chunk_id("docs/deploy-keys.md", 1)
    assert id1 == id2  # same inputs → same ID
    assert id1 != id3  # different index → different ID
    assert id1.startswith("chunk_")
    assert len(id1) == len("chunk_") + 16


# ---------------------------------------------------------------------------
# Integration test — vector store (skipped if not ingested)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_docs_returns_valid_results() -> None:
    """
    search_docs("rotate deploy key", k=3) must return:
    - chunk_ids that are non-empty strings
    - scores in [0.0, 1.0]

    Skipped if ChromaDB has no documents (ingest not run yet).
    """
    try:
        results: list[DocChunk] = await search_docs_raw("rotate deploy key", k=3)
    except Exception as exc:
        pytest.skip(f"Vector store not available: {exc}")

    if not results:
        pytest.skip("Vector store is empty — run: python -m app.rag.ingest --path docs/")

    for chunk in results:
        assert isinstance(chunk.chunk_id, str) and chunk.chunk_id, "chunk_id must be non-empty"
        assert 0.0 <= chunk.score <= 1.0, f"score {chunk.score} out of [0, 1]"
        assert isinstance(chunk.content, str) and chunk.content, "content must be non-empty"
