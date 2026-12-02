"""Offline unit tests: no model downloads, no network, no API key."""

import numpy as np

from src.chunking.chunker import chunk_pages
from src.ingestion.pdf_loader import clean_text
from src.prompts.templates import NOT_FOUND_MESSAGE, SYSTEM_PROMPT, build_context, build_user_prompt
from src.retrieval.retriever import Retriever
from src.vectordb.store import VectorStore


class FakeEmbedder:
    """Deterministic bag-of-keywords embedder for tests."""

    device = "cpu"
    vocab = ["dropout", "attention", "gradient", "pooling"]

    def encode(self, texts, show_progress=False):
        out = []
        for t in texts:
            v = np.array([t.lower().count(w) for w in self.vocab], dtype=np.float32) + 1e-3
            out.append(v / np.linalg.norm(v))
        return np.vstack(out)


def make_store(tmp_path):
    chunks = [
        {"id": "a", "page": 10, "text": "dropout randomly zeroes activations to reduce overfitting"},
        {"id": "b", "page": 20, "text": "attention weights are computed with queries and keys"},
        {"id": "c", "page": 30, "text": "gradient descent updates parameters along the negative gradient"},
    ]
    emb = FakeEmbedder()
    store = VectorStore(tmp_path / "vs", "test")
    store.add(chunks, emb.encode([c["text"] for c in chunks]))
    return emb, store


def test_clean_text_collapses_blank_lines_and_trailing_space():
    assert clean_text("a  \n\n\n\nb\x00") == "a\n\nb"


def test_chunks_keep_page_numbers_and_drop_tiny_fragments():
    pages = [{"page": 7, "text": "word " * 400}, {"page": 8, "text": "tiny"}]
    chunks = chunk_pages(pages, chunk_size=300, chunk_overlap=30, min_chunk_chars=50)
    assert chunks and all(c["page"] == 7 for c in chunks)
    assert all(len(c["text"]) >= 50 for c in chunks)
    assert len({c["id"] for c in chunks}) == len(chunks)


def test_vector_store_returns_nearest_chunk_first(tmp_path):
    emb, store = make_store(tmp_path)
    res = store.query(emb.encode(["what is dropout"])[0], n_results=3)
    assert res[0]["id"] == "a" and res[0]["page"] == 10
    assert store.count() == 3


def test_retriever_without_rerank_respects_top_k(tmp_path):
    emb, store = make_store(tmp_path)
    r = Retriever(emb, store, top_k=2, rerank=False)
    out = r.retrieve("attention keys queries")
    assert len(out) == 2 and out[0]["id"] == "b"


def test_retriever_empty_query_returns_nothing(tmp_path):
    emb, store = make_store(tmp_path)
    assert Retriever(emb, store, rerank=False).retrieve("   ") == []


def test_prompt_contains_numbered_context_pages_and_refusal_rule():
    chunks = [{"page": 12, "text": "alpha"}, {"page": 99, "text": "beta"}]
    ctx = build_context(chunks)
    assert "[1] (PDF page 12)" in ctx and "[2] (PDF page 99)" in ctx
    prompt = build_user_prompt("Why?", chunks)
    assert "Question: Why?" in prompt
    assert NOT_FOUND_MESSAGE in SYSTEM_PROMPT
