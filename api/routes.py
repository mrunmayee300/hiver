"""FastAPI routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.schemas import (
    EvaluateRequest,
    EvaluateResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
)
from api.service import get_service
from config import get_settings
from logging_utils import setup_logging

logger = setup_logging("api.routes")
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness / readiness probe."""
    settings = get_settings()
    service = get_service()
    return HealthResponse(
        status="ok",
        openai_configured=settings.has_openai_key,
        index_ready=service.index_ready,
        embedding_model=settings.embedding_model,
        generation_model=settings.openai_model,
    )


@router.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    """Generate a grounded reply (and optional evaluation report)."""
    service = get_service()
    try:
        if not service.index_ready:
            service.initialize()
        payload = service.generate(
            subject=req.subject,
            body=req.body,
            top_k=req.top_k,
            response_style=req.response_style,
            intent_hint=req.intent_hint,
            category=req.category,
            department=req.department,
            evaluate=req.evaluate,
            reference_reply=req.reference_reply,
        )
        return GenerateResponse(**payload)
    except Exception as exc:
        logger.exception("generate failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/evaluate", response_model=EvaluateResponse)
def evaluate(req: EvaluateRequest) -> EvaluateResponse:
    """Evaluate a generated reply with the hybrid metric suite."""
    service = get_service()
    try:
        payload = service.evaluate_reply(
            subject=req.subject,
            body=req.body,
            generated_reply=req.generated_reply,
            reference_reply=req.reference_reply,
            similarity_scores=req.similarity_scores,
            skip_judge=req.skip_judge,
        )
        return EvaluateResponse(**payload)
    except Exception as exc:
        logger.exception("evaluate failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
