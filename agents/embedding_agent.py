"""
Embedding Agent - Generates dense vector embeddings from text chunks
using the sentence-transformers library (all-MiniLM-L6-v2 model).
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.error("sentence-transformers not installed. Run: pip install sentence-transformers")


class EmbeddingAgent:
    """
    Generates embeddings using HuggingFace sentence-transformers.
    Default model: sentence-transformers/all-MiniLM-L6-v2 (384 dimensions)
    """

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str = None):
        """
        Args:
            model_name: HuggingFace model name. Defaults to all-MiniLM-L6-v2.
        """
        self.model_name = model_name or self.DEFAULT_MODEL
        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> "SentenceTransformer":
        """Lazy-load the model on first use."""
        if self._model is None:
            if not SENTENCE_TRANSFORMERS_AVAILABLE:
                raise RuntimeError("sentence-transformers is not installed.")
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            logger.info(f"Model loaded. Embedding dimension: {self._model.get_sentence_embedding_dimension()}")
        return self._model

    @property
    def embedding_dimension(self) -> int:
        """Return the dimensionality of embeddings produced by the loaded model."""
        return self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str], batch_size: int = 32, show_progress: bool = False) -> list[list[float]]:
        """
        Generate embeddings for a list of text strings.

        Args:
            texts: List of text chunks to embed
            batch_size: Batch size for inference
            show_progress: Whether to show a progress bar

        Returns:
            List of embedding vectors (each a list of floats)
        """
        if not texts:
            logger.warning("EmbeddingAgent.embed() called with empty text list.")
            return []

        logger.info(f"Generating embeddings for {len(texts)} chunks (batch_size={batch_size})")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True  # L2 normalize for cosine similarity
        )

        # Convert numpy arrays to plain Python lists for JSON serialization / ChromaDB
        result = [emb.tolist() for emb in embeddings]
        logger.info(f"Embeddings generated: {len(result)} vectors of dim {len(result[0]) if result else 0}")
        return result

    def embed_single(self, text: str) -> list[float]:
        """
        Convenience method to embed a single string.

        Returns:
            Single embedding vector as a list of floats
        """
        result = self.embed([text])
        return result[0] if result else []
