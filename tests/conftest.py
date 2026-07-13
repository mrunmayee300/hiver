"""Pytest configuration and shared fixtures."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Use a small embedding model for fast tests
os.environ.setdefault("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
os.environ.setdefault("ALLOW_OFFLINE_MODE", "true")
os.environ.setdefault("OPENAI_API_KEY", "")
os.environ.setdefault("BERTSCORE_ENABLED", "false")

from config import reload_settings  # noqa: E402
from dataset.generator import generate_dataset  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def tmp_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("email_ai_data")


@pytest.fixture(scope="session")
def sample_df(tmp_data_dir: Path) -> pd.DataFrame:
    """Generate a small balanced dataset for tests."""
    reload_settings()
    path = tmp_data_dir / "emails.csv"
    df = generate_dataset(n_samples=100, seed=7, output_path=path)
    return df


@pytest.fixture(scope="session")
def train_test(sample_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    from evaluation.validator import ValidationRunner

    runner = ValidationRunner()
    return runner.prepare_splits(sample_df, seed=7)
