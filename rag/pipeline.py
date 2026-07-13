"""End-to-end RAG + generation pipeline."""

from __future__ import annotations

from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from config import get_settings
from llm.generator import GenerationResult, ReplyGenerator
from logging_utils import setup_logging
from rag.retriever import EmailRetriever, construct_context

logger = setup_logging("rag.pipeline")


class PipelineResult(BaseModel):
    """Full pipeline output for one incoming email."""

    generation: GenerationResult
    context: str = ""
    query: dict[str, Any] = Field(default_factory=dict)


class EmailRAGPipeline:
    """Retrieve similar emails and generate a grounded reply."""

    def __init__(
        self,
        retriever: EmailRetriever | None = None,
        generator: ReplyGenerator | None = None,
    ) -> None:
        self.settings = get_settings()
        self.retriever = retriever or EmailRetriever()
        self.generator = generator or ReplyGenerator()
        self._ready = False

    def initialize(self, train_df: pd.DataFrame | None = None) -> None:
        """Ensure retrieval index is available."""
        self.retriever.ensure_index(train_df=train_df)
        self._ready = True
        logger.info("RAG pipeline initialized")

    def run(
        self,
        subject: str,
        body: str,
        top_k: int | None = None,
        response_style: str | None = None,
        intent_hint: str | None = None,
        exclude_ids: set[str] | None = None,
        category: str | None = None,
        department: str | None = None,
    ) -> PipelineResult:
        """Execute retrieval + generation for one email."""
        if not self._ready:
            self.initialize()

        extra = {}
        if category:
            extra["category"] = category
        if department:
            extra["department"] = department
        if intent_hint:
            extra["intent"] = intent_hint

        retrieved = self.retriever.retrieve(
            subject=subject,
            body=body,
            top_k=top_k,
            exclude_ids=exclude_ids,
            extra_fields=extra or None,
        )
        generation = self.generator.generate(
            subject=subject,
            body=body,
            retrieved_examples=retrieved,
            response_style=response_style,
            intent_hint=intent_hint,
        )
        return PipelineResult(
            generation=generation,
            context=construct_context(retrieved),
            query={"subject": subject, "body": body},
        )
