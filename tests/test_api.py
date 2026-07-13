"""API integration tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(monkeypatch, tmp_path, sample_df):
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("ALLOW_OFFLINE_MODE", "true")
    monkeypatch.setenv("DATASET_PATH", str(tmp_path / "emails.csv"))
    monkeypatch.setenv("EMBEDDINGS_DIR", str(tmp_path / "store"))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LOGS_DIR", str(tmp_path / "logs"))

    sample_df.to_csv(tmp_path / "emails.csv", index=False)

    from config import reload_settings
    import api.service as service_mod

    reload_settings()
    service_mod._service = None

    from api.app_factory import create_app

    app = create_app()
    # Avoid heavy startup double-init race: initialize explicitly with small model
    from api.service import get_service
    from embeddings.embedder import EmbeddingModel
    from rag.retriever import EmailRetriever

    svc = get_service()
    svc.pipeline.retriever = EmailRetriever(
        embedding_model=EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")
    )
    svc.initialize()
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"


def test_generate_and_evaluate(client):
    payload = {
        "subject": "Need a refund",
        "body": "I was charged twice for order 999. Please refund one charge.",
        "top_k": 3,
        "evaluate": True,
        "response_style": "empathetic",
    }
    r = client.post("/generate", json=payload)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["generated_reply"]
    assert isinstance(data["retrieved_examples"], list)
    assert data["evaluation"] is not None
    assert "final_accuracy_score" in data["evaluation"]

    ev = client.post(
        "/evaluate",
        json={
            "subject": payload["subject"],
            "body": payload["body"],
            "generated_reply": data["generated_reply"],
            "reference_reply": "I've refunded the duplicate charge for order 999.",
            "similarity_scores": data["similarity_scores"],
            "skip_judge": False,
        },
    )
    assert ev.status_code == 200
    assert 0 <= ev.json()["final_accuracy_score"] <= 100
