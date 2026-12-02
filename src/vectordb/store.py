"""Persistent ChromaDB vector store (cosine space)."""

from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings


class VectorStore:
    def __init__(self, persist_dir: str | Path, collection_name: str = "ml_book"):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_dir), settings=Settings(anonymized_telemetry=False))
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(name=self.collection_name, metadata={"hnsw:space": "cosine"})

    def add(self, chunks: list[dict], embeddings: np.ndarray, batch_size: int = 500) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.collection.add(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[{"page": int(c["page"])} for c in batch],
                embeddings=embeddings[i : i + batch_size].tolist(),
            )

    def query(self, query_embedding: np.ndarray, n_results: int) -> list[dict]:
        n = min(n_results, self.count())
        if n == 0:
            return []
        res = self.collection.query(query_embeddings=[query_embedding.tolist()], n_results=n)
        out = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            out.append({"id": cid, "text": doc, "page": meta["page"], "score": 1.0 - float(dist)})
        return out
