"""Reply generation orchestration."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from llm.client import LLMClient, LLMResponse
from llm.prompts import build_generation_messages
from logging_utils import setup_logging

logger = setup_logging("llm.generator")


class GenerationResult(BaseModel):
    """Structured generation output."""

    generated_response: str
    retrieved_examples: list[dict[str, Any]] = Field(default_factory=list)
    similarity_scores: list[float] = Field(default_factory=list)
    reasoning_metadata: dict[str, Any] = Field(default_factory=dict)
    generation_time_seconds: float = 0.0
    token_usage: dict[str, int] = Field(default_factory=dict)
    model: str = ""
    offline: bool = False


class ReplyGenerator:
    """Generate grounded email replies from retrieved context."""

    def __init__(self, client: LLMClient | None = None) -> None:
        self.client = client or LLMClient()

    def generate(
        self,
        subject: str,
        body: str,
        retrieved_examples: list[dict[str, Any]],
        response_style: str | None = None,
        intent_hint: str | None = None,
    ) -> GenerationResult:
        """Generate a reply using structured prompts and retrieved examples."""
        messages = build_generation_messages(
            subject=subject,
            body=body,
            retrieved_examples=retrieved_examples,
            response_style=response_style,
            intent_hint=intent_hint,
        )
        start = time.perf_counter()
        llm_response: LLMResponse = self.client.chat(messages)
        elapsed = time.perf_counter() - start

        scores = [float(ex.get("score", 0.0)) for ex in retrieved_examples]
        metadata = {
            "num_retrieved": len(retrieved_examples),
            "avg_retrieval_similarity": float(sum(scores) / len(scores)) if scores else 0.0,
            "response_style": response_style,
            "intent_hint": intent_hint,
            "prompt_roles": [m["role"] for m in messages],
        }

        logger.info(
            "Generated reply in %.2fs (tokens=%d, offline=%s)",
            elapsed,
            llm_response.total_tokens,
            llm_response.offline,
        )

        return GenerationResult(
            generated_response=llm_response.content.strip(),
            retrieved_examples=retrieved_examples,
            similarity_scores=scores,
            reasoning_metadata=metadata,
            generation_time_seconds=elapsed,
            token_usage={
                "prompt_tokens": llm_response.prompt_tokens,
                "completion_tokens": llm_response.completion_tokens,
                "total_tokens": llm_response.total_tokens,
            },
            model=llm_response.model,
            offline=llm_response.offline,
        )
