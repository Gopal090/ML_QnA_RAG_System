"""Two-stage retrieval: dense vector search, then optional cross-encoder re-ranking."""

from src.embeddings.embedder import Embedder
from src.utils.helpers import setup_logger
from src.vectordb.store import VectorStore

logger = setup_logger("retrieval")


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        top_k: int = 5,
        candidate_k: int = 20,
        rerank: bool = True,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.rerank_default = rerank
        self.reranker_model = reranker_model
        self._reranker = None

    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.reranker_model, device=self.embedder.device)
            logger.info(f"Cross-encoder '{self.reranker_model}' loaded")
        return self._reranker

    def retrieve(self, query: str, top_k: int | None = None, rerank: bool | None = None) -> list[dict]:
        """Return the top_k most relevant chunks as dicts: id, text, page, score (+ rerank_score)."""
        if not query or not query.strip():
            return []
        k = top_k or self.top_k
        use_rerank = self.rerank_default if rerank is None else rerank

        q_emb = self.embedder.encode([query])[0]
        candidates = self.store.query(q_emb, n_results=max(self.candidate_k, k) if use_rerank else k)
        if not candidates:
            return []
        if not use_rerank:
            return candidates[:k]

        scores = self._get_reranker().predict([(query, c["text"]) for c in candidates])
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)
        candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
        return candidates[:k]
