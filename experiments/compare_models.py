"""CLI entry for model comparison experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.service import get_service
from experiments import compare_models, save_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gpt-4o-mini", "gpt-4.1"],
    )
    parser.add_argument("--skip-judge", action="store_true", default=True)
    args = parser.parse_args()

    service = get_service()
    service.initialize()
    assert service.test_df is not None
    df = compare_models(
        retriever=service.pipeline.retriever,
        test_df=service.test_df,
        models=args.models,
        n_samples=args.n,
        skip_judge=args.skip_judge,
    )
    path = save_experiment(df, "model_comparison")
    print(df.groupby("model")["final_accuracy_score"].mean())
    print("Saved", path)


if __name__ == "__main__":
    main()
