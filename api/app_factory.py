"""API package — FastAPI app factory."""

from __future__ import annotations

from fastapi import FastAPI

from api.routes import router
from logging_utils import setup_logging

logger = setup_logging("api")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Email AI Suggested Response System",
        description=(
            "RAG-grounded email reply generation with a hybrid accuracy evaluation framework."
        ),
        version="1.0.0",
    )
    app.include_router(router)

    @app.on_event("startup")
    def _startup() -> None:
        from api.service import get_service

        logger.info("Starting Email AI API — initializing service")
        service = get_service()
        try:
            service.initialize()
        except Exception as exc:
            logger.error("Startup initialization deferred due to: %s", exc)

    return app
