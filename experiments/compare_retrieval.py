"""CLI entry for retrieval-depth experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.service import get_service
from experiments import compare_retrieval_k, save_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--skip-judge", action="store_true", default=True)
    args = parser.parse_args()

    service = get_service()
    service.initialize()
    assert service.test_df is not None
    df = compare_retrieval_k(
        pipeline=service.pipeline,
        test_df=service.test_df,
        n_samples=args.n,
        skip_judge=args.skip_judge,
    )
    path = save_experiment(df, "retrieval_k_comparison")
    print(df.groupby("top_k")["final_accuracy_score"].mean())
    print("Saved", path)


if __name__ == "__main__":
    main()
