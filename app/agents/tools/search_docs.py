"""
search_docs tool — used by KnowledgeAgent.

Uses local sentence-transformers for embeddings (same model as ingest.py).
Applies conditional cross-encoder reranking (E4) when >= 3 chunks returned.
"""
import asyncio
import logging
from dataclasses import dataclass, field

import chromadb
from sentence_transformers import SentenceTransformer

from app.rag.reranker import rerank
from app.settings import settings

logger = logging.getLogger(__name__)

_collection: chromadb.Collection | None = None
_model = SentenceTransformer("all-MiniLM-L6-v2")


def _get_collection() -> chromadb.Collection:
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        _collection = client.get_or_create_collection(
            name="helix_docs",
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


@dataclass
class DocChunk:
    chunk_id: str
    score: float
    content: str
    metadata: dict = field(default_factory=dict)  # type: ignore[type-arg]


def _embed_query(query: str) -> list[float]:
    return _model.encode([query], normalize_embeddings=True)[0].tolist()


def format_chunks_for_agent(chunks: list[DocChunk]) -> str:
    parts = []
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        parts.append(
            f"[{chunk.chunk_id}] (score: {chunk.score:.2f}, source: {source})\n{chunk.content}"
        )
    return "\n\n---\n\n".join(parts)


async def search_docs(query: str, k: int = 5, product_area: str | None = None) -> str:
    """
    Search Helix documentation for the top-k most relevant chunks.

    Retrieves candidates from ChromaDB (bi-encoder), then conditionally
    reranks using a cross-encoder when >= 3 chunks are returned (E4).

    Args:
        query: natural language question from the user
        k: number of chunks to return (default 5)
        product_area: optional metadata filter e.g. "security", "ci-cd"

    Returns:
        Formatted string of chunks with IDs and similarity scores.
        Always cite chunk IDs in your answer e.g. [chunk_abc123].
    """
    try:
        collection = _get_collection()
        query_embedding = await asyncio.to_thread(_embed_query, query)

        where: dict | None = None  # type: ignore[type-arg]
        if product_area:
            where = {"product_area": product_area}

        count = collection.count()
        if count == 0:
            return "No documentation has been ingested yet. Please run the ingest script first."

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, count),
            where=where,
            include=["documents", "distances", "metadatas"],
        )

        chunks: list[DocChunk] = []
        for chunk_id, distance, doc, meta in zip(
            results["ids"][0],
            results["distances"][0],
            results["documents"][0],  # type: ignore[index]
            results["metadatas"][0],  # type: ignore[index]
        ):
            score = round(1.0 - float(distance) / 2.0, 4)
            if score >= settings.score_threshold:
                chunks.append(DocChunk(
                    chunk_id=chunk_id,
                    score=score,
                    content=doc,
                    metadata=meta or {},
                ))

        if not chunks:
            return "No relevant documentation found for this query. Please try rephrasing."

        # E4 — conditional reranking (only when >= 3 chunks)
        chunks = await rerank(query, chunks)

        return format_chunks_for_agent(chunks)

    except Exception as exc:
        logger.error("search_docs failed: %s", exc)
        raise


async def search_docs_raw(query: str, k: int = 5) -> list[DocChunk]:
    """Return raw DocChunk list — used by tests."""
    collection = _get_collection()
    query_embedding = await asyncio.to_thread(_embed_query, query)

    count = collection.count()
    if count == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, count),
        include=["documents", "distances", "metadatas"],
    )

    chunks: list[DocChunk] = []
    for chunk_id, distance, doc, meta in zip(
        results["ids"][0],
        results["distances"][0],
        results["documents"][0],  # type: ignore[index]
        results["metadatas"][0],  # type: ignore[index]
    ):
        score = round(1.0 - float(distance) / 2.0, 4)
        chunks.append(DocChunk(chunk_id=chunk_id, score=score, content=doc, metadata=meta or {}))

    return sorted(chunks, key=lambda c: c.score, reverse=True)

