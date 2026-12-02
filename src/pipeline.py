"""End-to-end RAG pipeline: ingest a book once, then answer questions with page citations."""

import time

from src.chunking.chunker import chunk_pages
from src.embeddings.embedder import Embedder
from src.ingestion.pdf_loader import load_pdf_pages
from src.prompts.templates import NOT_FOUND_MESSAGE
from src.retrieval.retriever import Retriever
from src.utils.helpers import load_config, resolve, setup_logger
from src.vectordb.store import VectorStore

logger = setup_logger("pipeline")


class RAGPipeline:
    def __init__(self, config: dict | None = None):
        self.cfg = config or load_config()
        e = self.cfg["embeddings"]
        self.embedder = Embedder(e["model_name"], e.get("device", "auto"), e.get("batch_size", 128))
        self.store = VectorStore(resolve(self.cfg["data"]["vector_dir"]), self.cfg["vectordb"]["collection_name"])
        r = self.cfg["retrieval"]
        self.retriever = Retriever(
            self.embedder,
            self.store,
            top_k=r["top_k"],
            candidate_k=r["candidate_k"],
            rerank=r["rerank"],
            reranker_model=r["reranker_model"],
        )
        self._llm = None

    # ---- indexing -------------------------------------------------------------------------
    def ingest(self, pdf_path: str | None = None, reset: bool = True) -> dict:
        """Extract, chunk, embed and index the book. Returns simple statistics."""
        start = time.time()
        pdf = resolve(pdf_path or self.cfg["data"]["book_pdf"])
        pages = load_pdf_pages(pdf)
        c = self.cfg["chunking"]
        chunks = chunk_pages(pages, c["chunk_size"], c["chunk_overlap"], c["min_chunk_chars"])
        if reset:
            self.store.reset()
        embeddings = self.embedder.encode([ch["text"] for ch in chunks], show_progress=True)
        self.store.add(chunks, embeddings)
        stats = {"pages": len(pages), "chunks": len(chunks), "seconds": round(time.time() - start, 1)}
        logger.info(f"Indexed {stats}")
        return stats

    # ---- question answering ---------------------------------------------------------------
    @property
    def llm(self):
        if self._llm is None:
            from src.llm.groq_client import GroqLLM

            m = self.cfg["llm"]
            self._llm = GroqLLM(m["model"], m.get("temperature", 0.1), m.get("max_tokens", 700))
        return self._llm

    def ask(self, question: str, top_k: int | None = None) -> dict:
        """Answer a question from the book. Returns {'answer', 'sources', 'grounded'}."""
        chunks = self.retriever.retrieve(question, top_k=top_k)
        min_score = self.cfg["retrieval"].get("min_rerank_score")
        if not chunks or (min_score is not None and "rerank_score" in chunks[0] and chunks[0]["rerank_score"] < min_score):
            return {"answer": NOT_FOUND_MESSAGE, "sources": [], "grounded": False}
        answer = self.llm.answer(question, chunks)
        sources = [{"rank": i, "page": c["page"], "text": c["text"], "score": c.get("rerank_score", c["score"])} for i, c in enumerate(chunks, 1)]
        return {"answer": answer, "sources": sources, "grounded": NOT_FOUND_MESSAGE not in answer}
