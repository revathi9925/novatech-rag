"""Persistent ChromaDB wrapper (cosine space)."""
from __future__ import annotations

import hashlib

import chromadb


class VectorStore:
    def __init__(self, path: str = "chroma_db", name: str = "novatech",
                 embedding_function=None):
        self.client = chromadb.PersistentClient(path=path)
        kwargs = {"embedding_function": embedding_function} if embedding_function else {}
        self.col = self.client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}, **kwargs
        )

    def count(self) -> int:
        return self.col.count()

    def add_chunks(self, chunks: list[dict]) -> int:
        """Upsert chunks (idempotent: re-uploading the same file adds nothing new)."""
        for i in range(0, len(chunks), 256):
            batch = chunks[i : i + 256]
            ids = [
                hashlib.sha1(
                    f"{c['source']}|{c['page']}|{c['chunk']}|{c['text']}".encode()
                ).hexdigest()
                for c in batch
            ]
            self.col.upsert(
                ids=ids,
                documents=[c["text"] for c in batch],
                metadatas=[
                    {"source": c["source"], "page": c["page"], "chunk": c["chunk"]}
                    for c in batch
                ],
            )
        return len(chunks)

    def query(self, text: str, k: int) -> list[dict]:
        n = self.count()
        if n == 0:
            return []
        res = self.col.query(query_texts=[text], n_results=min(k, n))
        hits = []
        for id_, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            hits.append({"id": id_, "text": doc, "source": meta["source"],
                         "page": meta["page"], "sem": 1.0 - dist, "tfidf": None})
        return hits

    def all_chunks(self) -> list[dict]:
        res = self.col.get(include=["documents", "metadatas"])
        return [
            {"id": i, "text": d, "source": m["source"], "page": m["page"]}
            for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])
        ]

    def embeddings_matrix(self):
        """Return (chunks, ndarray of embeddings) for visualisation."""
        import numpy as np

        res = self.col.get(include=["documents", "metadatas", "embeddings"])
        chunks = [
            {"id": i, "text": d, "source": m["source"], "page": m["page"]}
            for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])
        ]
        emb = res["embeddings"]
        return chunks, (np.array(emb) if emb is not None and len(emb) else np.zeros((0, 2)))

    def list_docs(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.all_chunks():
            counts[c["source"]] = counts.get(c["source"], 0) + 1
        return counts

    def delete_doc(self, source: str) -> None:
        self.col.delete(where={"source": source})
