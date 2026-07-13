"""Application service: bootstrap dataset, index, pipeline, evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config import get_settings
from dataset.generator import generate_dataset
from evaluation.scorer import EvaluationReport, HybridEvaluator
from logging_utils import setup_logging
from rag.pipeline import EmailRAGPipeline, PipelineResult

logger = setup_logging("service")


class EmailAIService:
    """Singleton-style application service used by API and CLI."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.pipeline = EmailRAGPipeline()
        self.evaluator = HybridEvaluator()
        self.train_df: pd.DataFrame | None = None
        self.test_df: pd.DataFrame | None = None
        self._initialized = False

    @property
    def index_ready(self) -> bool:
        return self._initialized and self.pipeline._ready

    def ensure_dataset(self) -> pd.DataFrame:
        """Load dataset CSV or generate if missing."""
        path = self.settings.dataset_path
        if not path.exists():
            logger.info("Dataset missing; generating 1000 samples")
            return generate_dataset(n_samples=1000, seed=42, output_path=path)
        return pd.read_csv(path)

    def initialize(self, rebuild_index: bool = False) -> None:
        """Bootstrap dataset splits and retrieval index."""
        self.settings.ensure_directories()
        try:
            import nltk

            for pkg in ("punkt", "punkt_tab"):
                try:
                    nltk.data.find(f"tokenizers/{pkg}")
                except LookupError:
                    nltk.download(pkg, quiet=True)
        except Exception as exc:
            logger.warning("NLTK bootstrap skipped: %s", exc)

        df = self.ensure_dataset()

        from evaluation.validator import ValidationRunner

        runner = ValidationRunner(pipeline=self.pipeline, evaluator=self.evaluator)
        self.train_df, self.test_df = runner.prepare_splits(df, seed=42)

        index_path = self.settings.embeddings_dir / "index.faiss"
        if rebuild_index and index_path.exists():
            index_path.unlink(missing_ok=True)
            meta = self.settings.embeddings_dir / "metadata.json"
            meta.unlink(missing_ok=True)

        self.pipeline.initialize(train_df=self.train_df)
        from evaluation.metrics import MetricComputer

        self.evaluator.metric_computer = MetricComputer(
            embedding_model=self.pipeline.retriever.embedding_model
        )
        self._initialized = True
        logger.info(
            "Service ready (train=%d, test=%d, openai=%s)",
            len(self.train_df),
            len(self.test_df),
            self.settings.has_openai_key,
        )

    def generate(
        self,
        subject: str,
        body: str,
        top_k: int = 5,
        response_style: str | None = None,
        intent_hint: str | None = None,
        category: str | None = None,
        department: str | None = None,
        evaluate: bool = True,
        reference_reply: str | None = None,
    ) -> dict[str, Any]:
        """Generate a reply and optionally evaluate it."""
        if not self._initialized:
            self.initialize()

        result: PipelineResult = self.pipeline.run(
            subject=subject,
            body=body,
            top_k=top_k,
            response_style=response_style,
            intent_hint=intent_hint,
            category=category,
            department=department,
        )
        payload: dict[str, Any] = {
            "generated_reply": result.generation.generated_response,
            "retrieved_examples": result.generation.retrieved_examples,
            "similarity_scores": result.generation.similarity_scores,
            "reasoning_metadata": result.generation.reasoning_metadata,
            "generation_time_seconds": result.generation.generation_time_seconds,
            "token_usage": result.generation.token_usage,
            "model": result.generation.model,
            "offline": result.generation.offline,
            "evaluation": None,
        }
        if evaluate:
            report = self.evaluate_reply(
                subject=subject,
                body=body,
                generated_reply=result.generation.generated_response,
                reference_reply=reference_reply,
                similarity_scores=result.generation.similarity_scores,
            )
            payload["evaluation"] = report
        return payload

    def evaluate_reply(
        self,
        body: str,
        generated_reply: str,
        subject: str = "",
        reference_reply: str | None = None,
        similarity_scores: list[float] | None = None,
        skip_judge: bool = False,
    ) -> dict[str, Any]:
        """Evaluate a reply and return a serializable report."""
        report: EvaluationReport = self.evaluator.evaluate(
            email_body=body,
            generated_reply=generated_reply,
            reference_reply=reference_reply,
            subject=subject,
            similarity_scores=similarity_scores or [],
            skip_judge=skip_judge,
        )
        return {
            "final_accuracy_score": report.final_accuracy_score,
            "explanation": report.explanation,
            "metrics": report.metrics.model_dump(),
            "judge": report.judge.model_dump() if report.judge else None,
            "weights": report.weights,
            "weighted_components": report.weighted_components,
            "details": report.details,
        }

    def run_validation(
        self,
        n_samples: int = 200,
        skip_judge: bool = False,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Run held-out validation and export reports."""
        if not self._initialized:
            self.initialize()
        from evaluation.validator import ValidationRunner, write_plotly_dashboard

        assert self.test_df is not None
        runner = ValidationRunner(pipeline=self.pipeline, evaluator=self.evaluator)
        results = runner.run(
            test_df=self.test_df,
            n_samples=n_samples,
            top_k=top_k,
            skip_judge=skip_judge,
        )
        artifacts = runner.export_reports(results)
        html = self.settings.reports_dir / "latest_dashboard.html"
        write_plotly_dashboard(results, html)
        artifacts["plotly_dashboard"] = html
        return {
            "n_samples": len(results),
            "mean_accuracy": float(results["final_accuracy_score"].mean()),
            "artifacts": {k: str(v) for k, v in artifacts.items()},
        }


_service: EmailAIService | None = None


def get_service() -> EmailAIService:
    """Return process-wide service instance."""
    global _service
    if _service is None:
        _service = EmailAIService()
    return _service
