from rag.retrieval import Retriever, is_sufficient


def test_upsert_is_idempotent(filled_store):
    from rag.ingest import chunk_pages, extract_pages
    from tests.conftest import DOCS

    before = filled_store.count()
    filled_store.add_chunks(chunk_pages(extract_pages(DOCS["ml.txt"].encode(), "ml.txt"), 120, 20))
    assert filled_store.count() == before


def test_list_and_delete_docs(filled_store):
    assert set(filled_store.list_docs()) == {"ml.txt", "cook.txt"}
    filled_store.delete_doc("cook.txt")
    assert set(filled_store.list_docs()) == {"ml.txt"}


def test_all_methods_find_the_right_document(filled_store):
    r = Retriever(filled_store)
    for method in ("semantic", "tfidf", "hybrid"):
        hits = r.search("how does gradient descent use the learning rate", method, 2)
        assert hits and hits[0]["source"] == "ml.txt", method


def test_evidence_gate_refuses_out_of_scope_query(filled_store):
    hits = Retriever(filled_store).search("quantum cryptography zebra", "tfidf", 3)
    assert not is_sufficient(hits)


def test_evidence_gate_accepts_relevant_query(filled_store):
    hits = Retriever(filled_store).search("sourdough starter and flour", "tfidf", 3)
    assert is_sufficient(hits)


def test_hybrid_respects_k(filled_store):
    assert len(Retriever(filled_store).search("training loss", "hybrid", 2)) <= 2
