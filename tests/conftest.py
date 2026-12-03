import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CHROMA_PATH", tempfile.mkdtemp())  # importing api.py must not touch real data


class HashEmbedding(EmbeddingFunction):
    """Deterministic bag-of-words embedder so tests need no model download."""

    def __init__(self):
        pass

    @staticmethod
    def name():
        return "hash-test"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return HashEmbedding()

    def __call__(self, input: Documents) -> Embeddings:
        out = []
        for text in input:
            v = np.zeros(256)
            for w in re.findall(r"[a-z]+", text.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
            n = np.linalg.norm(v)
            out.append((v / (n or 1)).tolist())
        return out


@pytest.fixture
def store(tmp_path):
    from rag.store import VectorStore

    return VectorStore(str(tmp_path / "db"), "testcol", embedding_function=HashEmbedding())


DOCS = {
    "ml.txt": "Gradient descent minimises a loss function by following the negative gradient. "
              "Learning rate controls the step size of each update during training.",
    "cook.txt": "Sourdough bread needs a fermented starter, flour, water and salt. "
                "Bake the loaf in a hot oven until the crust turns golden brown.",
}


@pytest.fixture
def filled_store(store):
    from rag.ingest import chunk_pages, extract_pages

    for name, text in DOCS.items():
        store.add_chunks(chunk_pages(extract_pages(text.encode(), name), 120, 20))
    return store
