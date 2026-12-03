"""FastAPI backend: ingest documents and query them over HTTP.

Run:  uvicorn api:app --reload      then open http://localhost:8000/docs
"""
from __future__ import annotations

import os
from typing import Callable

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag.ingest import chunk_pages, extract_pages
from rag.llm import generate_answer
from rag.retrieval import (DEFAULT_SEM_THRESHOLD, DEFAULT_TFIDF_THRESHOLD, METHODS,
                           Retriever, is_sufficient)
from rag.store import VectorStore


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)
    method: str = "hybrid"
    k: int = Field(4, ge=1, le=10)


def create_app(store: VectorStore | None = None, llm: Callable | None = None) -> FastAPI:
    store = store or VectorStore(os.getenv("CHROMA_PATH", "chroma_db"))
    llm = llm or generate_answer
    retriever = Retriever(store)
    app = FastAPI(title="NovaTech RAG API", version="1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": store.count()}

    @app.post("/ingest")
    async def ingest(files: list[UploadFile] = File(...), chunk_size: int = 800, overlap: int = 150):
        if overlap >= chunk_size:
            raise HTTPException(422, "overlap must be smaller than chunk_size")
        added = {}
        for f in files:
            if not f.filename.lower().endswith((".pdf", ".txt")):
                raise HTTPException(415, f"Unsupported file type: {f.filename}")
            pages = extract_pages(await f.read(), f.filename)
            added[f.filename] = store.add_chunks(chunk_pages(pages, chunk_size, overlap))
        return {"indexed_chunks": added, "total_chunks": store.count()}

    @app.get("/documents")
    def documents():
        return store.list_docs()

    @app.delete("/documents/{name}")
    def delete_document(name: str):
        if name not in store.list_docs():
            raise HTTPException(404, "Document not found")
        store.delete_doc(name)
        return {"deleted": name}

    @app.post("/query")
    def query(req: QueryRequest):
        if req.method not in METHODS:
            raise HTTPException(422, f"method must be one of {METHODS}")
        if store.count() == 0:
            raise HTTPException(409, "No documents indexed yet")
        hits = retriever.search(req.question, req.method, req.k)
        sources = [{"source": h["source"], "page": h["page"], "text": h["text"],
                    "semantic_score": h.get("sem"), "tfidf_score": h.get("tfidf")} for h in hits]
        if not is_sufficient(hits, DEFAULT_SEM_THRESHOLD, DEFAULT_TFIDF_THRESHOLD):
            return {"answer": None, "sufficient_evidence": False, "sources": sources}
        try:
            answer = llm(req.question, hits)
        except RuntimeError as e:  # e.g. missing API key
            raise HTTPException(503, str(e))
        except Exception as e:
            raise HTTPException(502, f"LLM call failed: {e}")
        return {"answer": answer, "sufficient_evidence": True, "sources": sources}

    return app


app = create_app()
