"""Embedding generation, FAISS storage, and semantic search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from logging_utils import setup_logging

logger = setup_logging("embeddings")


class EmbeddingModel:
    """Sentence-transformer embedding model wrapper (BGE by default)."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        from config import get_settings

        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.batch_size = batch_size or settings.embedding_batch_size
        self.device = self._resolve_device(device or settings.embedding_device)
        self._model = None

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s on %s", self.model_name, self.device)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """
        Embed a list of texts.

        BGE models benefit from instruction prefixes for queries; for document
        indexing we embed raw text. Callers may prepend query instructions.
        """
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 64,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str, normalize: bool = True) -> np.ndarray:
        """Embed a single query with BGE query instruction prefix when using BGE."""
        query = text
        if "bge" in self.model_name.lower():
            query = f"Represent this sentence for searching relevant passages: {text}"
        return self.embed([query], normalize=normalize)[0]

    @property
    def dimension(self) -> int:
        model = self._load()
        return int(model.get_sentence_embedding_dimension())


class FaissVectorStore:
    """FAISS-backed vector store with metadata persistence."""

    def __init__(self, dimension: int) -> None:
        import faiss

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)  # cosine via normalized vectors
        self.ids: list[str] = []
        self.metadatas: list[dict[str, Any]] = []

    def add(
        self,
        vectors: np.ndarray,
        ids: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Expected vectors of shape (n, {self.dimension}), got {vectors.shape}"
            )
        if len(ids) != vectors.shape[0]:
            raise ValueError("ids length must match number of vectors")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        normalized = (vectors / norms).astype(np.float32)
        self.index.add(normalized)
        self.ids.extend(ids)
        if metadatas is None:
            metadatas = [{} for _ in ids]
        self.metadatas.extend(metadatas)
        logger.info("Added %d vectors (total=%d)", len(ids), self.index.ntotal)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if self.index.ntotal == 0:
            return []
        q = query_vector.astype(np.float32).reshape(1, -1)
        norm = np.linalg.norm(q)
        if norm > 0:
            q = q / norm
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q, k)
        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append(
                {
                    "id": self.ids[idx],
                    "score": float(score),
                    "metadata": self.metadatas[idx],
                }
            )
        return results

    def save(self, directory: Path) -> None:
        import faiss

        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        meta = {"ids": self.ids, "metadatas": self.metadatas, "dimension": self.dimension}
        (directory / "metadata.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Saved FAISS index to %s (%d vectors)", directory, self.index.ntotal)

    @classmethod
    def load(cls, directory: Path) -> "FaissVectorStore":
        import faiss

        meta_path = directory / "metadata.json"
        index_path = directory / "index.faiss"
        if not meta_path.exists() or not index_path.exists():
            raise FileNotFoundError(f"No FAISS store found at {directory}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        store = cls(dimension=int(meta["dimension"]))
        store.index = faiss.read_index(str(index_path))
        store.ids = list(meta["ids"])
        store.metadatas = list(meta["metadatas"])
        logger.info("Loaded FAISS index from %s (%d vectors)", directory, store.index.ntotal)
        return store


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors."""
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def build_email_document(row: dict[str, Any]) -> str:
    """Build searchable text from an email row."""
    return (
        f"Subject: {row.get('subject', '')}\n"
        f"Intent: {row.get('intent', '')}\n"
        f"Department: {row.get('department', '')}\n"
        f"Category: {row.get('category', '')}\n"
        f"Body: {row.get('body', '')}"
    )
