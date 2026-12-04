from rag.evaluation import run_eval
from rag.retrieval import Retriever


def test_chunk_level_keyword_metrics(filled_store):
    qa = [
        {"question": "how does gradient descent work", "expected_source": "ml.txt",
         "expected_keywords": ["gradient"], "answerable": True},
        {"question": "quantum cryptography zebra", "expected_source": None,
         "expected_keywords": [], "answerable": False},
    ]
    rows = {r["method"]: r for r in run_eval(Retriever(filled_store), qa, k=2)}
    assert rows["tfidf"]["kw_hit@k"] == 1.0 and rows["tfidf"]["kw_MRR"] > 0
    assert rows["tfidf"]["refusal_ok"] == 1.0
