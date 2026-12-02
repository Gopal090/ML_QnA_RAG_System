"""API tests with the pipeline replaced by a stub (no models, no network)."""

from fastapi.testclient import TestClient

import src.api.app as api


class StubStore:
    def __init__(self, n):
        self.n = n

    def count(self):
        return self.n


class StubPipeline:
    def __init__(self, n=5):
        self.store = StubStore(n)

    def ask(self, question, top_k=5):
        return {"answer": "stub answer [1]", "grounded": True, "sources": [{"rank": 1, "page": 3, "text": "ctx", "score": 0.9}]}


def test_health_reports_index_size(monkeypatch):
    monkeypatch.setattr(api, "_pipeline", StubPipeline(42))
    r = TestClient(api.app).get("/health")
    assert r.status_code == 200 and r.json()["indexed_chunks"] == 42


def test_query_returns_answer_with_sources(monkeypatch):
    monkeypatch.setattr(api, "_pipeline", StubPipeline())
    r = TestClient(api.app).post("/query", json={"question": "What is dropout?"})
    body = r.json()
    assert r.status_code == 200 and body["grounded"] and body["sources"][0]["page"] == 3


def test_query_rejects_too_short_question(monkeypatch):
    monkeypatch.setattr(api, "_pipeline", StubPipeline())
    assert TestClient(api.app).post("/query", json={"question": "hi"}).status_code == 422


def test_query_on_empty_index_returns_conflict(monkeypatch):
    monkeypatch.setattr(api, "_pipeline", StubPipeline(0))
    assert TestClient(api.app).post("/query", json={"question": "What is dropout?"}).status_code == 409
