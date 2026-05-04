"""
E4 — LLM Reranker using cross-encoder (local, no API quota needed).

Uses sentence-transformers CrossEncoder (cross-encoder/ms-marco-MiniLM-L-6-v2).
Conditional reranking — only activates when >= RERANK_THRESHOLD chunks returned.
Drops chunks below RERANK_MIN_SCORE after reranking.

Why cross-encoder over bi-encoder (ChromaDB):
- Bi-encoder (ChromaDB): embeds query and doc separately, fast but less accurate
- Cross-encoder: scores query+doc together, slower but much more accurate
- We use bi-encoder for fast candidate retrieval, cross-encoder to rerank top results
"""
import asyncio
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Reranking thresholds
RERANK_THRESHOLD = 3       # only rerank if >= this many chunks returned
RERANK_MIN_SCORE = 0.0     # drop chunks below this cross-encoder score after reranking
RERANK_TOP_K = 5           # keep top-k after reranking

_reranker = None


def _get_reranker():
    """Lazy-load cross-encoder model (loaded once, reused across requests)."""
    global _reranker
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            logger.info("Cross-encoder reranker loaded")
        except Exception as e:
            logger.warning("Could not load cross-encoder: %s — reranking disabled", e)
            _reranker = None
    return _reranker


def _rerank_sync(query: str, chunks: list) -> list:
    """Synchronous reranking — run in thread to avoid blocking event loop."""
    reranker = _get_reranker()
    if reranker is None:
        return chunks

    # Score each chunk against the query
    pairs = [[query, chunk.content] for chunk in chunks]
    scores = reranker.predict(pairs)

    # Attach cross-encoder score to each chunk
    scored = list(zip(scores, chunks))

    # Filter below threshold
    scored = [(s, c) for s, c in scored if s >= RERANK_MIN_SCORE]

    # Sort by cross-encoder score descending
    scored.sort(key=lambda x: x[0], reverse=True)

    # Return top-k chunks with updated scores
    result = []
    for score, chunk in scored[:RERANK_TOP_K]:
        chunk.score = round(float(score), 4)
        result.append(chunk)

    return result


async def rerank(query: str, chunks: list) -> list:
    """
    Conditionally rerank chunks using cross-encoder.

    Only activates if len(chunks) >= RERANK_THRESHOLD.
    Returns original chunks unchanged if threshold not met or model unavailable.

    Args:
        query: the user's original search query
        chunks: list of DocChunk from ChromaDB

    Returns:
        Reranked and filtered list of DocChunk
    """
    if len(chunks) < RERANK_THRESHOLD:
        logger.debug(
            "Reranking skipped — only %d chunks (threshold: %d)",
            len(chunks), RERANK_THRESHOLD
        )
        return chunks

    logger.debug("Reranking %d chunks for query: %s", len(chunks), query[:50])

    try:
        reranked = await asyncio.to_thread(_rerank_sync, query, chunks)
        logger.debug("Reranking complete — %d chunks after filtering", len(reranked))
        return reranked if reranked else chunks
    except Exception as e:
        logger.error("Reranking failed: %s — returning original chunks", e)
        return chunks
