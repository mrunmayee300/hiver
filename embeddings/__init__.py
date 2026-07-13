"""Public exports for the embeddings package."""

from embeddings.embedder import (
    EmbeddingModel,
    FaissVectorStore,
    build_email_document,
    cosine_similarity,
)

__all__ = [
    "EmbeddingModel",
    "FaissVectorStore",
    "build_email_document",
    "cosine_similarity",
]
