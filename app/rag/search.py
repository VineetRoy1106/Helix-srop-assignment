import chromadb
from sentence_transformers import SentenceTransformer
from app.settings import settings

# Load model once
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load vector DB
client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
collection = client.get_collection("helix_docs")


def search_docs(query: str, k: int = 3):
    query_emb = model.encode([query], normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=query_emb,
        n_results=k
    )

    output = []

    for i in range(len(results["ids"][0])):
        output.append({
            "chunk_id": results["ids"][0][i],
            "score": 1 - results["distances"][0][i],  # similarity
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i]  # ✅ IMPORTANT
        })

    return output