"""Tests for embeddings and retrieval."""

from __future__ import annotations

import numpy as np
import pandas as pd

from embeddings.embedder import EmbeddingModel, FaissVectorStore, cosine_similarity
from rag.retriever import EmailRetriever


def test_cosine_similarity_identical():
    v = np.array([1.0, 0.0, 0.0])
    assert abs(cosine_similarity(v, v) - 1.0) < 1e-6


def test_faiss_roundtrip(tmp_path):
    store = FaissVectorStore(dimension=4)
    vectors = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    store.add(
        vectors,
        ids=["a", "b", "c"],
        metadatas=[{"email_id": "a"}, {"email_id": "b"}, {"email_id": "c"}],
    )
    results = store.search(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), top_k=2)
    assert results[0]["id"] in {"a", "c"}
    store.save(tmp_path / "store")
    loaded = FaissVectorStore.load(tmp_path / "store")
    assert loaded.index.ntotal == 3


def test_retriever_top_k(train_test, tmp_path, monkeypatch):
    train_df, _ = train_test
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    from config import reload_settings

    reload_settings()
    retriever = EmailRetriever(
        embedding_model=EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")
    )
    retriever.build_index(train_df.head(40), persist=True, store_dir=tmp_path / "idx")
    hit = train_df.iloc[0]
    results = retriever.retrieve(
        subject=str(hit["subject"]),
        body=str(hit["body"]),
        top_k=5,
        exclude_ids={str(hit["email_id"])},
    )
    assert 1 <= len(results) <= 5
    assert "score" in results[0]
    assert results[0]["score"] >= results[-1]["score"]
