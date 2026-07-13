"""Unit tests for dataset generation."""

from __future__ import annotations

import pandas as pd

from dataset.generator import CATEGORIES, generate_dataset


REQUIRED_COLUMNS = {
    "email_id",
    "thread_id",
    "sender",
    "receiver",
    "subject",
    "body",
    "intent",
    "urgency",
    "sentiment",
    "department",
    "difficulty",
    "response",
    "response_style",
    "category",
}


def test_generate_dataset_shape_and_columns(tmp_path):
    path = tmp_path / "emails.csv"
    df = generate_dataset(n_samples=100, seed=1, output_path=path)
    assert len(df) == 100
    assert REQUIRED_COLUMNS.issubset(set(df.columns))
    assert path.exists()


def test_dataset_balanced_categories(tmp_path):
    df = generate_dataset(n_samples=200, seed=2, output_path=tmp_path / "e.csv")
    counts = df["category"].value_counts()
    assert set(CATEGORIES) == set(counts.index)
    assert counts.max() - counts.min() <= 1


def test_bodies_and_responses_nonempty(sample_df: pd.DataFrame):
    assert sample_df["body"].str.len().min() > 10
    assert sample_df["response"].str.len().min() > 10
    assert sample_df["email_id"].is_unique
