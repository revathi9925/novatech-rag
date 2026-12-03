import pytest
from fastapi.testclient import TestClient

from api import create_app


@pytest.fixture
def client(store):
    return TestClient(create_app(store, llm=lambda q, hits: f"fake answer using {len(hits)} chunks [1]"))


def _upload(client, name, text):
    return client.post("/ingest", files=[("files", (name, text.encode(), "text/plain"))])


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_query_before_ingest_returns_409(client):
    assert client.post("/query", json={"question": "anything here"}).status_code == 409


def test_ingest_then_query_returns_answer_with_sources(client):
    r = _upload(client, "ml.txt", "Gradient descent minimises a loss function using the learning rate.")
    assert r.status_code == 200 and r.json()["total_chunks"] >= 1
    r = client.post("/query", json={"question": "what is gradient descent", "method": "tfidf"})
    body = r.json()
    assert r.status_code == 200 and body["sufficient_evidence"] is True
    assert body["answer"].startswith("fake answer")
    assert body["sources"][0]["source"] == "ml.txt" and body["sources"][0]["page"] == 1


def test_out_of_scope_question_is_refused_without_llm_call(client):
    _upload(client, "ml.txt", "Gradient descent minimises a loss function using the learning rate.")
    body = client.post("/query", json={"question": "quantum cryptography zebra", "method": "tfidf"}).json()
    assert body["sufficient_evidence"] is False and body["answer"] is None


def test_validation_errors(client):
    _upload(client, "ml.txt", "some text about models")
    assert client.post("/query", json={"question": "ok?? fine", "method": "nope"}).status_code == 422
    assert client.post("/ingest", files=[("files", ("a.docx", b"x", "application/x"))]).status_code == 415


def test_delete_document(client):
    _upload(client, "ml.txt", "some text about models")
    assert client.delete("/documents/ml.txt").status_code == 200
    assert client.delete("/documents/ml.txt").status_code == 404
