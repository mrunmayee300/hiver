"""RAG retrieval and context construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import get_settings
from embeddings.embedder import (
    EmbeddingModel,
    FaissVectorStore,
    build_email_document,
)
from logging_utils import setup_logging

logger = setup_logging("rag")


class EmailRetriever:
    """Embed emails and retrieve top-k similar historical examples."""

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        store: FaissVectorStore | None = None,
    ) -> None:
        self.settings = get_settings()
        self.embedding_model = embedding_model or EmbeddingModel(
            model_name=self.settings.embedding_model,
            device=self.settings.embedding_device,
            batch_size=self.settings.embedding_batch_size,
        )
        self.store = store
        self.dataframe: pd.DataFrame | None = None

    def build_index(
        self,
        df: pd.DataFrame,
        persist: bool = True,
        store_dir: Path | None = None,
    ) -> FaissVectorStore:
        """Build FAISS index from an email dataframe."""
        documents = [build_email_document(row) for row in df.to_dict(orient="records")]
        logger.info("Embedding %d documents with %s", len(documents), self.embedding_model.model_name)
        vectors = self.embedding_model.embed(documents, normalize=True)
        store = FaissVectorStore(dimension=vectors.shape[1])
        metadatas = df.to_dict(orient="records")
        ids = [str(x) for x in df["email_id"].tolist()]
        store.add(vectors, ids=ids, metadatas=metadatas)
        self.store = store
        self.dataframe = df
        if persist:
            target = store_dir or self.settings.embeddings_dir
            store.save(target)
            # Cache raw vectors for evaluation reuse
            np.save(target / "vectors.npy", vectors)
            df.to_parquet(target / "corpus.parquet", index=False)
        return store

    def load_index(self, store_dir: Path | None = None) -> FaissVectorStore:
        """Load a previously persisted FAISS index."""
        target = store_dir or self.settings.embeddings_dir
        self.store = FaissVectorStore.load(target)
        corpus_path = target / "corpus.parquet"
        if corpus_path.exists():
            self.dataframe = pd.read_parquet(corpus_path)
        elif self.settings.dataset_path.exists():
            self.dataframe = pd.read_csv(self.settings.dataset_path)
        return self.store

    def ensure_index(self, train_df: pd.DataFrame | None = None) -> FaissVectorStore:
        """Load index if present, otherwise build from train_df or full dataset."""
        target = self.settings.embeddings_dir
        index_path = target / "index.faiss"
        if index_path.exists():
            try:
                return self.load_index(target)
            except Exception as exc:
                logger.warning("Failed to load index (%s); rebuilding", exc)
        if train_df is None:
            if not self.settings.dataset_path.exists():
                raise FileNotFoundError(
                    f"Dataset not found at {self.settings.dataset_path}. Run dataset/generator.py first."
                )
            train_df = pd.read_csv(self.settings.dataset_path)
        return self.build_index(train_df, persist=True, store_dir=target)

    def retrieve(
        self,
        subject: str,
        body: str,
        top_k: int | None = None,
        exclude_ids: set[str] | None = None,
        extra_fields: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve top-k similar emails for an incoming message.

        Returns list of metadata dicts with an added 'score' field.
        """
        if self.store is None:
            raise RuntimeError("Index not loaded. Call ensure_index() first.")

        k = top_k or self.settings.retrieval_top_k
        query_row = {
            "subject": subject,
            "body": body,
            **(extra_fields or {}),
        }
        query_text = build_email_document(query_row)
        query_vec = self.embedding_model.embed_query(query_text, normalize=True)

        # Over-fetch if we need to exclude IDs (e.g., self in validation)
        fetch_k = k + (len(exclude_ids) if exclude_ids else 0) + 5
        raw = self.store.search(query_vec, top_k=fetch_k)

        results: list[dict[str, Any]] = []
        for item in raw:
            meta = dict(item["metadata"])
            email_id = str(meta.get("email_id", item["id"]))
            if exclude_ids and email_id in exclude_ids:
                continue
            meta["score"] = float(item["score"])
            meta["email_id"] = email_id
            results.append(meta)
            if len(results) >= k:
                break
        return results


def construct_context(retrieved: list[dict[str, Any]]) -> str:
    """Build a human-readable context block from retrieved examples."""
    if not retrieved:
        return "No similar historical emails found."
    parts: list[str] = []
    for i, ex in enumerate(retrieved, start=1):
        parts.append(
            f"--- Retrieved #{i} (similarity={ex.get('score', 0):.3f}) ---\n"
            f"Subject: {ex.get('subject', '')}\n"
            f"Intent: {ex.get('intent', '')}\n"
            f"Incoming: {ex.get('body', '')}\n"
            f"Reply: {ex.get('response', '')}"
        )
    return "\n\n".join(parts)
