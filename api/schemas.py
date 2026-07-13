"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    """Incoming email for reply generation."""

    subject: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    response_style: str | None = None
    intent_hint: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    evaluate: bool = True
    reference_reply: str | None = None
    category: str | None = None
    department: str | None = None


class EvaluateRequest(BaseModel):
    """Evaluate a generated reply against an email (and optional reference)."""

    subject: str = ""
    body: str = Field(..., min_length=1)
    generated_reply: str = Field(..., min_length=1)
    reference_reply: str | None = None
    similarity_scores: list[float] = Field(default_factory=list)
    skip_judge: bool = False


class HealthResponse(BaseModel):
    status: str
    openai_configured: bool
    index_ready: bool
    embedding_model: str
    generation_model: str


class GenerateResponse(BaseModel):
    generated_reply: str
    retrieved_examples: list[dict[str, Any]]
    similarity_scores: list[float]
    reasoning_metadata: dict[str, Any]
    generation_time_seconds: float
    token_usage: dict[str, int]
    model: str
    offline: bool
    evaluation: dict[str, Any] | None = None


class EvaluateResponse(BaseModel):
    final_accuracy_score: float
    explanation: str
    metrics: dict[str, Any]
    judge: dict[str, Any] | None = None
    weights: dict[str, float]
    weighted_components: dict[str, float]
    details: dict[str, Any] = Field(default_factory=dict)
