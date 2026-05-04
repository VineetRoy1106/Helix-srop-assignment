
import argparse
import asyncio
import hashlib
import logging
import re
from pathlib import Path
from typing import Any

import chromadb
import yaml
from sentence_transformers import SentenceTransformer

from app.settings import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ✅ Local embedding model (stable, no API issues)
model = SentenceTransformer("all-MiniLM-L6-v2")


# ------------------------
# Chunking
# ------------------------
def extract_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    match = re.match(r"^---\n(.*?)\n---\n", text, re.DOTALL)
    if not match:
        return {}, text
    try:
        metadata = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        metadata = {}
    return metadata, text[match.end():]


def chunk_by_heading(text: str, max_chars: int = 800) -> list[str]:
    sections = re.split(r"\n(?=#{2,3} )", text)
    chunks = []

    for section in sections:
        s = section.strip()
        if not s:
            continue

        if len(s) <= max_chars:
            chunks.append(s)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", s)
            curr, curr_len = [], 0

            for sent in sentences:
                if curr_len + len(sent) > max_chars and curr:
                    chunks.append(" ".join(curr))
                    curr, curr_len = [], 0
                curr.append(sent)
                curr_len += len(sent)

            if curr:
                chunks.append(" ".join(curr))

    return [c for c in chunks if c.strip()]

def make_chunk_id(file_path: str, chunk_index: int) -> str:
    """Deterministic chunk ID — re-ingest never duplicates."""
    raw = f"{file_path}::{chunk_index}"
    return "chunk_" + hashlib.sha256(raw.encode()).hexdigest()[:16]


# ------------------------
# Embeddings
# ------------------------
def embed_texts(texts: list[str]) -> list[list[float]]:
    return model.encode(texts, normalize_embeddings=True).tolist()


async def embed_in_batches(texts: list[str], batch_size: int = 64):
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        emb = await asyncio.to_thread(embed_texts, batch)
        out.extend(emb)
    return out


# ------------------------
# Ingestion
# ------------------------
async def ingest_directory(docs_path: Path, chunk_size: int):
    chroma_client = chromadb.PersistentClient(
        path=settings.chroma_persist_dir
    )

    collection = chroma_client.get_or_create_collection(
        name="helix_docs",
        metadata={"hnsw:space": "cosine"},
    )

    files = list(docs_path.rglob("*.md"))
    if not files:
        print("No markdown files found.")
        return

    print(f"Found {len(files)} markdown files")

    total_chunks = 0

    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        metadata, body = extract_frontmatter(text)
        metadata["source"] = file_path.name

        if "tags" in metadata and isinstance(metadata["tags"], list):
            metadata["tags"] = ",".join(metadata["tags"])

        chunks = chunk_by_heading(body, max_chars=chunk_size)
        if not chunks:
            continue

        print(f"{file_path.name}: {len(chunks)} chunks")

        # chunk_ids = [
        #     "chunk_" + hashlib.sha256(f"{file_path}:{i}".encode()).hexdigest()[:16]
        #     for i in range(len(chunks))
        # ]

        chunk_ids = [make_chunk_id(str(file_path), i) for i in range(len(chunks))]

        embeddings = await embed_in_batches(chunks)

        collection.upsert(
            ids=chunk_ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=[{**metadata, "index": i} for i in range(len(chunks))]
        )

        total_chunks += len(chunks)

    print(f"\n✅ Total chunks: {total_chunks}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=800)

    args = parser.parse_args()

    if not args.path.exists():
        print("Invalid path")
        return

    asyncio.run(ingest_directory(args.path, args.chunk_size))


if __name__ == "__main__":
    main()