"""Sentence-Transformer embeddings (normalised, so cosine similarity = dot product)."""

import numpy as np

from src.utils.helpers import setup_logger

logger = setup_logger("embeddings")


class Embedder:
    def __init__(self, model_name: str, device: str = "auto", batch_size: int = 128):
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        logger.info(f"Embedding model '{model_name}' loaded on {device}")

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        if not texts:
            return np.empty((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
