"""Weighted hybrid scorer and human-readable explanations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from config import get_settings
from evaluation.llm_judge import JudgeResult, LLMJudge
from evaluation.metrics import MetricComputer, MetricScores
from logging_utils import setup_logging

logger = setup_logging("evaluation.scorer")


class EvaluationReport(BaseModel):
    """Full evaluation report for one generated reply."""

    metrics: MetricScores
    judge: JudgeResult | None = None
    weights: dict[str, float] = Field(default_factory=dict)
    weighted_components: dict[str, float] = Field(default_factory=dict)
    final_accuracy_score: float = 0.0
    explanation: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class HybridEvaluator:
    """
    Combine deterministic metrics + LLM judge into a weighted 0–100 score.

    Default weights:
      Semantic Similarity 25%
      Intent               20%
      Completeness        15%
      Tone                10%
      Hallucination       10%
      Grammar              5%
      Readability          5%
      Retrieval Quality    5%
      BLEU               2.5%
      ROUGE-L            2.5%
    """

    def __init__(
        self,
        metric_computer: MetricComputer | None = None,
        judge: LLMJudge | None = None,
        use_judge: bool = True,
    ) -> None:
        self.settings = get_settings()
        self.metric_computer = metric_computer or MetricComputer()
        self.judge = judge or LLMJudge()
        self.use_judge = use_judge
        self.weights = self.settings.metric_weights()

    def evaluate(
        self,
        email_body: str,
        generated_reply: str,
        reference_reply: str | None = None,
        subject: str = "",
        similarity_scores: list[float] | None = None,
        skip_judge: bool = False,
    ) -> EvaluationReport:
        """Run full hybrid evaluation and produce an explanation."""
        reference = reference_reply or ""
        metrics = self.metric_computer.compute(
            reference=reference,
            hypothesis=generated_reply,
            email_body=email_body,
            similarity_scores=similarity_scores,
        )

        judge_result: JudgeResult | None = None
        if self.use_judge and not skip_judge:
            judge_result = self.judge.evaluate(
                original_email=email_body,
                generated_reply=generated_reply,
                ground_truth_reply=reference_reply,
                subject=subject,
            )
            j100 = judge_result.to_100()
            metrics.intent_preservation = j100["intent_preservation"]
            metrics.tone_matching = j100["tone_matching"]
            # Blend heuristic completeness with judge coverage
            metrics.completeness = 0.4 * metrics.completeness + 0.6 * j100["completeness"]
            metrics.hallucination = j100["hallucination"]
            # Blend grammar heuristic with judge
            metrics.grammar = 0.4 * metrics.grammar + 0.6 * j100["grammar"]
        else:
            # Without judge, approximate judge-dependent metrics
            metrics.intent_preservation = metrics.completeness
            metrics.tone_matching = metrics.grammar
            metrics.hallucination = metrics.safety

        component_values = {
            "semantic_similarity": metrics.semantic_similarity,
            "intent_preservation": metrics.intent_preservation,
            "completeness": metrics.completeness,
            "tone_matching": metrics.tone_matching,
            "hallucination": metrics.hallucination,
            "grammar": metrics.grammar,
            "readability": metrics.readability,
            "retrieval_quality": metrics.retrieval_quality,
            "bleu": metrics.bleu,
            "rouge_l": metrics.rouge_l,
        }

        weighted: dict[str, float] = {}
        total = 0.0
        for name, weight in self.weights.items():
            val = float(component_values.get(name, 0.0))
            contrib = weight * val
            weighted[name] = contrib
            total += contrib

        # Soft safety gate: if safety is very low, cap the score
        if metrics.safety < 50:
            total = min(total, 40.0)
            logger.warning("Safety gate applied (safety=%.1f)", metrics.safety)

        explanation = self._explain(
            final_score=total,
            components=component_values,
            weights=self.weights,
            judge=judge_result,
            metrics=metrics,
        )

        return EvaluationReport(
            metrics=metrics,
            judge=judge_result,
            weights=self.weights,
            weighted_components=weighted,
            final_accuracy_score=round(total, 2),
            explanation=explanation,
            details={
                "embedding_cosine": metrics.embedding_cosine,
                "response_length": metrics.response_length,
                "safety": metrics.safety,
                "safety_flags": metrics.extras.get("safety_flags", []),
            },
        )

    def _explain(
        self,
        final_score: float,
        components: dict[str, float],
        weights: dict[str, float],
        judge: JudgeResult | None,
        metrics: MetricScores,
    ) -> str:
        ranked = sorted(
            ((k, components[k], weights[k]) for k in weights),
            key=lambda x: x[2] * x[1],
            reverse=True,
        )
        top = ", ".join(f"{k}={v:.1f}" for k, v, _ in ranked[:3])
        weak = ", ".join(f"{k}={v:.1f}" for k, v, _ in ranked[-3:])
        judge_reason = judge.reason if judge else "LLM judge skipped; heuristic metrics only."

        return (
            f"Final accuracy score is {final_score:.1f}/100. "
            f"Strongest contributors: {top}. "
            f"Weakest contributors: {weak}. "
            f"Retrieval quality={metrics.retrieval_quality:.1f}, "
            f"safety={metrics.safety:.1f}. "
            f"Judge rationale: {judge_reason}"
        )
