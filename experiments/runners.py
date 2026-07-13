"""Experiment helpers: retrieval-k and model comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from config import get_settings
from evaluation.scorer import HybridEvaluator
from llm.client import LLMClient
from llm.generator import ReplyGenerator
from logging_utils import setup_logging
from rag.pipeline import EmailRAGPipeline
from rag.retriever import EmailRetriever

logger = setup_logging("experiments")


def compare_retrieval_k(
    pipeline: EmailRAGPipeline,
    test_df: pd.DataFrame,
    ks: list[int] | None = None,
    n_samples: int = 30,
    skip_judge: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Compare No Retrieval (k=0) vs Top-3 / Top-5 / Top-10.

    k=0 means generation without retrieved examples.
    """
    ks = ks or [0, 3, 5, 10]
    evaluator = HybridEvaluator(use_judge=not skip_judge)
    sample = test_df.sample(n=min(n_samples, len(test_df)), random_state=seed)
    rows: list[dict[str, Any]] = []

    for k in ks:
        for _, row in sample.iterrows():
            email_id = str(row["email_id"])
            if k == 0:
                generation = pipeline.generator.generate(
                    subject=str(row["subject"]),
                    body=str(row["body"]),
                    retrieved_examples=[],
                    response_style=str(row.get("response_style", "")),
                    intent_hint=str(row.get("intent", "")),
                )
                scores: list[float] = []
            else:
                result = pipeline.run(
                    subject=str(row["subject"]),
                    body=str(row["body"]),
                    top_k=k,
                    response_style=str(row.get("response_style", "")),
                    intent_hint=str(row.get("intent", "")),
                    exclude_ids={email_id},
                )
                generation = result.generation
                scores = generation.similarity_scores

            report = evaluator.evaluate(
                email_body=str(row["body"]),
                generated_reply=generation.generated_response,
                reference_reply=str(row["response"]),
                subject=str(row["subject"]),
                similarity_scores=scores,
                skip_judge=skip_judge,
            )
            rows.append(
                {
                    "email_id": email_id,
                    "top_k": k,
                    "final_accuracy_score": report.final_accuracy_score,
                    "retrieval_quality": report.metrics.retrieval_quality,
                    "semantic_similarity": report.metrics.semantic_similarity,
                    "completeness": report.metrics.completeness,
                }
            )
        logger.info("Completed retrieval comparison for k=%s", k)

    return pd.DataFrame(rows)


def compare_models(
    retriever: EmailRetriever,
    test_df: pd.DataFrame,
    models: list[str] | None = None,
    top_k: int = 5,
    n_samples: int = 20,
    skip_judge: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare generation quality across OpenAI model names."""
    settings = get_settings()
    models = models or [settings.openai_model, "gpt-4o-mini"]
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_models = []
    for m in models:
        if m not in seen:
            unique_models.append(m)
            seen.add(m)

    evaluator = HybridEvaluator(use_judge=not skip_judge)
    sample = test_df.sample(n=min(n_samples, len(test_df)), random_state=seed)
    rows: list[dict[str, Any]] = []

    for model in unique_models:
        pipeline = EmailRAGPipeline(
            retriever=retriever,
            generator=ReplyGenerator(client=LLMClient(model=model)),
        )
        pipeline._ready = True
        pipeline.retriever = retriever
        for _, row in sample.iterrows():
            email_id = str(row["email_id"])
            result = pipeline.run(
                subject=str(row["subject"]),
                body=str(row["body"]),
                top_k=top_k,
                exclude_ids={email_id},
            )
            report = evaluator.evaluate(
                email_body=str(row["body"]),
                generated_reply=result.generation.generated_response,
                reference_reply=str(row["response"]),
                subject=str(row["subject"]),
                similarity_scores=result.generation.similarity_scores,
                skip_judge=skip_judge,
            )
            rows.append(
                {
                    "email_id": email_id,
                    "model": model,
                    "final_accuracy_score": report.final_accuracy_score,
                    "offline": result.generation.offline,
                    "generation_time_seconds": result.generation.generation_time_seconds,
                }
            )
        logger.info("Completed model comparison for %s", model)

    return pd.DataFrame(rows)


def save_experiment(df: pd.DataFrame, name: str) -> Path:
    settings = get_settings()
    out = settings.reports_dir / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.csv"
    df.to_csv(path, index=False)
    summary = {
        "name": name,
        "n": len(df),
        "mean_accuracy": float(df["final_accuracy_score"].mean()),
    }
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path
