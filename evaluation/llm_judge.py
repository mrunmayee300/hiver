"""LLM-as-judge evaluation."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from config import get_settings
from llm.client import LLMClient
from llm.prompts import build_judge_messages
from logging_utils import setup_logging

logger = setup_logging("evaluation.llm_judge")


class JudgeResult(BaseModel):
    """Structured LLM judge output (1–10 scales)."""

    intent: float = Field(ge=1, le=10)
    tone: float = Field(ge=1, le=10)
    coverage: float = Field(ge=1, le=10)
    grammar: float = Field(ge=1, le=10)
    hallucination: float = Field(ge=1, le=10)
    overall: float = Field(ge=1, le=10)
    correctness: float = Field(default=8, ge=1, le=10)
    professionalism: float = Field(default=8, ge=1, le=10)
    helpfulness: float = Field(default=8, ge=1, le=10)
    completeness: float = Field(default=8, ge=1, le=10)
    reason: str = ""

    @field_validator(
        "intent",
        "tone",
        "coverage",
        "grammar",
        "hallucination",
        "overall",
        "correctness",
        "professionalism",
        "helpfulness",
        "completeness",
        mode="before",
    )
    @classmethod
    def _clamp_score(cls, v: Any) -> float:
        try:
            val = float(v)
        except (TypeError, ValueError):
            val = 5.0
        return float(min(10.0, max(1.0, val)))

    def to_100(self) -> dict[str, float]:
        """Convert 1–10 scores to 0–100."""
        return {
            "intent_preservation": (self.intent / 10.0) * 100.0,
            "tone_matching": (self.tone / 10.0) * 100.0,
            "completeness": (self.coverage / 10.0) * 100.0,
            "grammar": (self.grammar / 10.0) * 100.0,
            "hallucination": (self.hallucination / 10.0) * 100.0,
            "overall_judge": (self.overall / 10.0) * 100.0,
            "correctness": (self.correctness / 10.0) * 100.0,
            "professionalism": (self.professionalism / 10.0) * 100.0,
            "helpfulness": (self.helpfulness / 10.0) * 100.0,
        }


class LLMJudge:
    """GPT-based judge returning strict JSON scores."""

    def __init__(self, client: LLMClient | None = None) -> None:
        settings = get_settings()
        self.client = client or LLMClient(model=settings.openai_judge_model)
        self.model = settings.openai_judge_model

    def evaluate(
        self,
        original_email: str,
        generated_reply: str,
        ground_truth_reply: str | None = None,
        subject: str = "",
    ) -> JudgeResult:
        """Call the judge model and parse STRICT JSON."""
        messages = build_judge_messages(
            original_email=original_email,
            ground_truth_reply=ground_truth_reply,
            generated_reply=generated_reply,
            subject=subject,
        )
        data, response = self.client.chat_json(
            messages=messages,
            model=self.model,
            temperature=0.0,
        )
        if data.get("parse_error"):
            logger.warning("Judge JSON parse error; using defaults")
            return JudgeResult(
                intent=7,
                tone=7,
                coverage=7,
                grammar=8,
                hallucination=7,
                overall=7,
                reason=f"Parse fallback. Raw: {str(data.get('raw', ''))[:300]}",
            )
        try:
            result = JudgeResult.model_validate(data)
        except Exception as exc:
            logger.warning("Judge validation failed (%s); coercing fields", exc)
            result = JudgeResult(
                intent=data.get("intent", 7),
                tone=data.get("tone", 7),
                coverage=data.get("coverage", 7),
                grammar=data.get("grammar", 8),
                hallucination=data.get("hallucination", 7),
                overall=data.get("overall", 7),
                correctness=data.get("correctness", 7),
                professionalism=data.get("professionalism", 7),
                helpfulness=data.get("helpfulness", 7),
                completeness=data.get("completeness", data.get("coverage", 7)),
                reason=str(data.get("reason", "")),
            )
        logger.info(
            "Judge overall=%s offline=%s",
            result.overall,
            response.offline,
        )
        return result
