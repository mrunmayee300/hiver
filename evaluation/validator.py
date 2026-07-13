"""Batch validation, report export, and visualization."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from config import get_settings
from evaluation.scorer import EvaluationReport, HybridEvaluator
from logging_utils import setup_logging
from rag.pipeline import EmailRAGPipeline

logger = setup_logging("evaluation.validator")


class ValidationRunner:
    """Run generate+evaluate over held-out emails and produce artifacts."""

    def __init__(
        self,
        pipeline: EmailRAGPipeline | None = None,
        evaluator: HybridEvaluator | None = None,
    ) -> None:
        self.settings = get_settings()
        self.pipeline = pipeline or EmailRAGPipeline()
        self.evaluator = evaluator or HybridEvaluator()

    def prepare_splits(
        self,
        df: pd.DataFrame,
        seed: int = 42,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Create train/test split stratified by category when possible."""
        ratio = self.settings.train_split_ratio
        rng = np.random.default_rng(seed)
        train_parts: list[pd.DataFrame] = []
        test_parts: list[pd.DataFrame] = []
        for _, group in df.groupby("category"):
            idx = np.arange(len(group))
            rng.shuffle(idx)
            cut = int(len(group) * ratio)
            g = group.iloc[idx].reset_index(drop=True)
            train_parts.append(g.iloc[:cut])
            test_parts.append(g.iloc[cut:])
        train_df = pd.concat(train_parts, ignore_index=True)
        test_df = pd.concat(test_parts, ignore_index=True)
        logger.info("Split sizes: train=%d test=%d", len(train_df), len(test_df))
        return train_df, test_df

    def run(
        self,
        test_df: pd.DataFrame,
        n_samples: int = 200,
        top_k: int = 5,
        skip_judge: bool = False,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Generate replies and evaluate for up to n_samples test emails."""
        sample = test_df.sample(n=min(n_samples, len(test_df)), random_state=seed)
        rows: list[dict[str, Any]] = []

        if not self.pipeline._ready:
            raise RuntimeError("Pipeline not initialized with train index")

        for i, (_, row) in enumerate(sample.iterrows(), start=1):
            email_id = str(row["email_id"])
            logger.info("[%d/%d] Evaluating %s", i, len(sample), email_id)
            try:
                result = self.pipeline.run(
                    subject=str(row["subject"]),
                    body=str(row["body"]),
                    top_k=top_k,
                    response_style=str(row.get("response_style", "")),
                    intent_hint=str(row.get("intent", "")),
                    exclude_ids={email_id},
                    category=str(row.get("category", "")),
                    department=str(row.get("department", "")),
                )
                report: EvaluationReport = self.evaluator.evaluate(
                    email_body=str(row["body"]),
                    generated_reply=result.generation.generated_response,
                    reference_reply=str(row["response"]),
                    subject=str(row["subject"]),
                    similarity_scores=result.generation.similarity_scores,
                    skip_judge=skip_judge,
                )
                metrics = report.metrics.model_dump()
                judge = report.judge.model_dump() if report.judge else {}
                rows.append(
                    {
                        "email_id": email_id,
                        "category": row.get("category"),
                        "intent": row.get("intent"),
                        "urgency": row.get("urgency"),
                        "difficulty": row.get("difficulty"),
                        "subject": row.get("subject"),
                        "generated_response": result.generation.generated_response,
                        "ground_truth": row.get("response"),
                        "final_accuracy_score": report.final_accuracy_score,
                        "explanation": report.explanation,
                        "avg_retrieval_similarity": (
                            float(np.mean(result.generation.similarity_scores))
                            if result.generation.similarity_scores
                            else 0.0
                        ),
                        "generation_time_seconds": result.generation.generation_time_seconds,
                        "model": result.generation.model,
                        "offline": result.generation.offline,
                        **{f"metric_{k}": v for k, v in metrics.items() if k != "extras"},
                        **{f"judge_{k}": v for k, v in judge.items()},
                    }
                )
            except Exception as exc:
                logger.exception("Failed on %s: %s", email_id, exc)
                rows.append(
                    {
                        "email_id": email_id,
                        "category": row.get("category"),
                        "error": str(exc),
                        "final_accuracy_score": 0.0,
                    }
                )

        return pd.DataFrame(rows)

    def export_reports(
        self,
        results: pd.DataFrame,
        run_name: str | None = None,
    ) -> dict[str, Path]:
        """Write CSV, JSON, summary, and plots."""
        stamp = run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_dir = self.settings.reports_dir / stamp
        out_dir.mkdir(parents=True, exist_ok=True)

        csv_path = out_dir / "evaluation_results.csv"
        json_path = out_dir / "evaluation_results.json"
        summary_path = out_dir / "summary.json"

        results.to_csv(csv_path, index=False)
        results.to_json(json_path, orient="records", indent=2)

        summary = self._summarize(results)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        plot_paths = self.create_visualizations(results, out_dir)
        artifacts = {
            "csv": csv_path,
            "json": json_path,
            "summary": summary_path,
            **plot_paths,
        }
        logger.info("Wrote validation artifacts to %s", out_dir)
        return artifacts

    def _summarize(self, results: pd.DataFrame) -> dict[str, Any]:
        scores = results["final_accuracy_score"].dropna()
        metric_cols = [c for c in results.columns if c.startswith("metric_")]
        judge_cols = [
            c
            for c in results.columns
            if c.startswith("judge_") and c != "judge_reason"
        ]
        return {
            "n_samples": int(len(results)),
            "n_errors": int(results["final_accuracy_score"].eq(0).sum())
            if "error" in results.columns
            else 0,
            "mean_accuracy": float(scores.mean()) if len(scores) else 0.0,
            "std_accuracy": float(scores.std()) if len(scores) else 0.0,
            "median_accuracy": float(scores.median()) if len(scores) else 0.0,
            "mean_by_category": (
                results.groupby("category")["final_accuracy_score"].mean().to_dict()
                if "category" in results.columns
                else {}
            ),
            "mean_metrics": {
                c: float(results[c].mean())
                for c in metric_cols
                if pd.api.types.is_numeric_dtype(results[c])
            },
            "mean_judge": {
                c: float(results[c].mean())
                for c in judge_cols
                if c in results and pd.api.types.is_numeric_dtype(results[c])
            },
        }

    def create_visualizations(
        self,
        results: pd.DataFrame,
        out_dir: Path,
    ) -> dict[str, Path]:
        """Create dashboard plots for the evaluation run."""
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        sns.set_theme(style="whitegrid")

        # Accuracy distribution histogram
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(results["final_accuracy_score"].dropna(), bins=20, color="#2F6FED", edgecolor="white")
        ax.set_title("Accuracy Distribution")
        ax.set_xlabel("Final Accuracy Score")
        ax.set_ylabel("Count")
        p = out_dir / "accuracy_distribution.png"
        fig.tight_layout()
        fig.savefig(p, dpi=140)
        plt.close(fig)
        paths["plot_accuracy_hist"] = p

        # Metric box plots
        metric_cols = [
            c
            for c in results.columns
            if c.startswith("metric_")
            and c
            not in {
                "metric_extras",
            }
            and pd.api.types.is_numeric_dtype(results[c])
        ]
        if metric_cols:
            melt = results[metric_cols].melt(var_name="metric", value_name="score")
            melt["metric"] = melt["metric"].str.replace("metric_", "", regex=False)
            fig, ax = plt.subplots(figsize=(12, 5))
            sns.boxplot(data=melt, x="metric", y="score", ax=ax, color="#7AA2F7")
            ax.tick_params(axis="x", rotation=35)
            for label in ax.get_xticklabels():
                label.set_ha("right")
            ax.set_title("Metric Distribution")
            p = out_dir / "metric_boxplots.png"
            fig.tight_layout()
            fig.savefig(p, dpi=140)
            plt.close(fig)
            paths["plot_metric_box"] = p

        # Retrieval similarity
        if "avg_retrieval_similarity" in results.columns:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(
                results["avg_retrieval_similarity"].dropna(),
                bins=20,
                color="#3D9A6A",
                edgecolor="white",
            )
            ax.set_title("Retrieval Similarity Distribution")
            ax.set_xlabel("Average Cosine Similarity")
            p = out_dir / "retrieval_similarity.png"
            fig.tight_layout()
            fig.savefig(p, dpi=140)
            plt.close(fig)
            paths["plot_retrieval"] = p

        # LLM judge scores
        judge_cols = [
            c
            for c in [
                "judge_intent",
                "judge_tone",
                "judge_coverage",
                "judge_grammar",
                "judge_hallucination",
                "judge_overall",
            ]
            if c in results.columns
        ]
        if judge_cols:
            melt = results[judge_cols].melt(var_name="judge_metric", value_name="score")
            melt["judge_metric"] = melt["judge_metric"].str.replace("judge_", "", regex=False)
            fig, ax = plt.subplots(figsize=(9, 5))
            sns.barplot(data=melt, x="judge_metric", y="score", ax=ax, color="#E07A3D", errorbar="sd")
            ax.set_title("LLM Judge Scores (mean ± sd)")
            ax.set_ylim(0, 10)
            p = out_dir / "llm_judge_scores.png"
            fig.tight_layout()
            fig.savefig(p, dpi=140)
            plt.close(fig)
            paths["plot_judge"] = p

        # Radar chart of mean metrics
        radar_keys = [
            "metric_semantic_similarity",
            "metric_intent_preservation",
            "metric_completeness",
            "metric_tone_matching",
            "metric_hallucination",
            "metric_grammar",
            "metric_readability",
            "metric_retrieval_quality",
        ]
        radar_keys = [k for k in radar_keys if k in results.columns]
        if len(radar_keys) >= 3:
            labels = [k.replace("metric_", "") for k in radar_keys]
            values = [float(results[k].mean()) for k in radar_keys]
            values += values[:1]
            angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
            angles += angles[:1]
            fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
            ax.plot(angles, values, color="#2F6FED", linewidth=2)
            ax.fill(angles, values, color="#2F6FED", alpha=0.25)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_title("Mean Metric Radar")
            p = out_dir / "metric_radar.png"
            fig.tight_layout()
            fig.savefig(p, dpi=140)
            plt.close(fig)
            paths["plot_radar"] = p

        # Scatter: retrieval vs accuracy
        if "avg_retrieval_similarity" in results.columns:
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.scatter(
                results["avg_retrieval_similarity"],
                results["final_accuracy_score"],
                alpha=0.65,
                c="#2F6FED",
            )
            ax.set_xlabel("Avg Retrieval Similarity")
            ax.set_ylabel("Final Accuracy")
            ax.set_title("Retrieval Quality vs Accuracy")
            p = out_dir / "retrieval_vs_accuracy.png"
            fig.tight_layout()
            fig.savefig(p, dpi=140)
            plt.close(fig)
            paths["plot_scatter"] = p

        # Confusion-style matrix: predicted quality band vs difficulty
        if "difficulty" in results.columns:
            bands = pd.cut(
                results["final_accuracy_score"],
                bins=[-0.1, 50, 70, 85, 100],
                labels=["low", "mid", "high", "excellent"],
            )
            pivot = pd.crosstab(results["difficulty"], bands)
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.heatmap(pivot, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_title("Difficulty vs Accuracy Band")
            p = out_dir / "difficulty_confusion.png"
            fig.tight_layout()
            fig.savefig(p, dpi=140)
            plt.close(fig)
            paths["plot_confusion"] = p

            # Also write sklearn confusion for urgency if present
            if "urgency" in results.columns:
                y_true = results["urgency"].astype(str)
                y_pred = bands.astype(str)
                labels_u = sorted(y_true.unique())
                # Not same label space — skip classic CM; keep heatmap above
                _ = confusion_matrix  # imported for availability / future use

        # Category mean bar
        if "category" in results.columns:
            means = (
                results.groupby("category")["final_accuracy_score"].mean().sort_values()
            )
            fig, ax = plt.subplots(figsize=(10, 6))
            means.plot(kind="barh", ax=ax, color="#5B8DEF")
            ax.set_title("Mean Accuracy by Category")
            ax.set_xlabel("Mean Final Accuracy")
            p = out_dir / "accuracy_by_category.png"
            fig.tight_layout()
            fig.savefig(p, dpi=140)
            plt.close(fig)
            paths["plot_by_category"] = p

        return paths


def write_plotly_dashboard(results: pd.DataFrame, out_path: Path) -> Path:
    """Optional interactive Plotly HTML dashboard."""
    import plotly.express as px
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Accuracy Distribution",
            "Retrieval vs Accuracy",
            "Judge Overall",
            "Category Means",
        ),
    )
    fig.add_trace(
        go.Histogram(x=results["final_accuracy_score"], name="accuracy"),
        row=1,
        col=1,
    )
    if "avg_retrieval_similarity" in results.columns:
        fig.add_trace(
            go.Scatter(
                x=results["avg_retrieval_similarity"],
                y=results["final_accuracy_score"],
                mode="markers",
                name="retrieval",
            ),
            row=1,
            col=2,
        )
    if "judge_overall" in results.columns:
        fig.add_trace(
            go.Histogram(x=results["judge_overall"], name="judge"),
            row=2,
            col=1,
        )
    if "category" in results.columns:
        means = results.groupby("category")["final_accuracy_score"].mean().reset_index()
        fig.add_trace(
            go.Bar(x=means["category"], y=means["final_accuracy_score"], name="by_cat"),
            row=2,
            col=2,
        )
    fig.update_layout(height=800, title_text="Email AI Evaluation Dashboard", showlegend=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path))
    return out_path
