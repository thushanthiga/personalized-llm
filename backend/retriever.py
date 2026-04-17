"""
Retriever: manages ChromaDB collections and semantic search.
Uses Ollama's nomic-embed-text for local embeddings (no API key needed).
Falls back to sentence-transformers if Ollama embedding isn't available.
"""

import os
import hashlib
import httpx
import json
from typing import Optional

import chromadb
from chromadb.config import Settings

DB_PATH = os.getenv("CHROMA_PATH", "./data/chromadb")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


# ── Embedding ─────────────────────────────────────────────────────────────────

def _embed_ollama(texts: list[str]) -> list[list[float]]:
    """Get embeddings from Ollama."""
    embeddings = []
    for text in texts:
        r = httpx.post(
            f"{OLLAMA_BASE}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=30,
        )
        r.raise_for_status()
        embeddings.append(r.json()["embedding"])
    return embeddings


def _embed_sentence_transformers(texts: list[str]) -> list[list[float]]:
    """Fallback: use sentence-transformers locally."""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        return model.encode(texts).tolist()
    except ImportError:
        raise RuntimeError(
            "No embedding backend found. Either:\n"
            "  1. Pull Ollama embed model: ollama pull nomic-embed-text\n"
            "  2. Install: pip install sentence-transformers"
        )


def embed(texts: list[str]) -> list[list[float]]:
    """Embed texts using Ollama (preferred) or sentence-transformers (fallback)."""
    try:
        return _embed_ollama(texts)
    except Exception:
        return _embed_sentence_transformers(texts)


# ── Retriever class ───────────────────────────────────────────────────────────

class Retriever:
    def __init__(self, db_path: str = DB_PATH):
        os.makedirs(db_path, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False),
        )

    def _get_or_create_collection(self, name: str):
        return self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def list_collections(self) -> list[str]:
        return [c.name for c in self.client.list_collections()]

    def delete_collection(self, name: str):
        try:
            self.client.delete_collection(name)
        except Exception:
            pass

    def add_documents(self, chunks: list[dict], collection: str = "default") -> int:
        """Embed and store document chunks. Returns count added."""
        if not chunks:
            return 0

        col = self._get_or_create_collection(collection)
        texts = [c["text"] for c in chunks]
        sources = [c["source"] for c in chunks]

        # Deduplicate by content hash
        ids = [hashlib.md5(t.encode()).hexdigest() for t in texts]

        # Embed in batches of 32
        all_embeddings = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            all_embeddings.extend(embed(batch))

        col.upsert(
            ids=ids,
            embeddings=all_embeddings,
            documents=texts,
            metadatas=[{"source": s} for s in sources],
        )
        return len(chunks)

    def query(self, query: str, collection: str = "default", top_k: int = 4) -> list[dict]:
        """Retrieve top-k relevant chunks for a query."""
        try:
            col = self._get_or_create_collection(collection)
            if col.count() == 0:
                return []
            q_embed = embed([query])[0]
            results = col.query(
                query_embeddings=[q_embed],
                n_results=min(top_k, col.count()),
                include=["documents", "metadatas", "distances"],
            )
            docs = []
            for text, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                docs.append({
                    "text": text,
                    "source": meta.get("source", "unknown"),
                    "score": round(1 - dist, 4),  # cosine similarity
                })
            return docs
        except Exception as e:
            print(f"Query error: {e}")
            return []
