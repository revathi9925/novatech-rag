"""Semantic, TF-IDF and hybrid (reciprocal rank fusion) retrieval + evidence gate."""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

METHODS = ["hybrid", "semantic", "tfidf"]
DEFAULT_SEM_THRESHOLD = 0.25    # cosine similarity
DEFAULT_TFIDF_THRESHOLD = 0.08


class Retriever:
    def __init__(self, store):
        self.store = store
        self._count = -1
        self._chunks: list[dict] = []
        self._vec = None
        self._mat = None

    def _ensure_tfidf(self) -> None:
        n = self.store.count()
        if n == self._count:
            return
        self._count = n
        self._chunks = self.store.all_chunks()
        self._vec = self._mat = None
        if self._chunks:
            try:
                self._vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english",
                                            sublinear_tf=True)
                self._mat = self._vec.fit_transform([c["text"] for c in self._chunks])
            except ValueError:  # empty vocabulary
                self._vec = self._mat = None

    def semantic(self, q: str, k: int) -> list[dict]:
        return self.store.query(q, k)

    def tfidf(self, q: str, k: int) -> list[dict]:
        self._ensure_tfidf()
        if self._vec is None:
            return []
        scores = cosine_similarity(self._vec.transform([q]), self._mat).ravel()
        top = scores.argsort()[::-1][:k]
        return [dict(self._chunks[i], sem=None, tfidf=float(scores[i]))
                for i in top if scores[i] > 0]

    def hybrid(self, q: str, k: int, rrf_c: int = 60) -> list[dict]:
        sem, tf = self.semantic(q, k * 2), self.tfidf(q, k * 2)
        fused: dict[str, dict] = {}
        for ranked in (sem, tf):
            for rank, h in enumerate(ranked):
                e = fused.setdefault(h["id"], dict(h, rrf=0.0))
                e["rrf"] += 1.0 / (rrf_c + rank + 1)
                if h["sem"] is not None:
                    e["sem"] = h["sem"]
                if h["tfidf"] is not None:
                    e["tfidf"] = h["tfidf"]
        return sorted(fused.values(), key=lambda h: h["rrf"], reverse=True)[:k]

    def search(self, q: str, method: str = "hybrid", k: int = 4) -> list[dict]:
        return {"semantic": self.semantic, "tfidf": self.tfidf, "hybrid": self.hybrid}[method](q, k)


def is_sufficient(hits: list[dict], sem_thr: float = DEFAULT_SEM_THRESHOLD,
                  tfidf_thr: float = DEFAULT_TFIDF_THRESHOLD) -> bool:
    """Evidence gate: refuse when no retrieved chunk is convincingly relevant."""
    return any(
        (h.get("sem") is not None and h["sem"] >= sem_thr)
        or (h.get("tfidf") is not None and h["tfidf"] >= tfidf_thr)
        for h in hits
    )
