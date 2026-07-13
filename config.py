"""Central configuration for the Email AI Suggested Response System."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_judge_model: str = Field(default="gpt-4o-mini", alias="OPENAI_JUDGE_MODEL")
    openai_max_retries: int = Field(default=3, alias="OPENAI_MAX_RETRIES")
    openai_timeout: float = Field(default=60.0, alias="OPENAI_TIMEOUT")
    openai_temperature: float = Field(default=0.3, alias="OPENAI_TEMPERATURE")

    # Embeddings
    embedding_model: str = Field(
        default="BAAI/bge-large-en-v1.5",
        alias="EMBEDDING_MODEL",
    )
    embedding_batch_size: int = Field(default=32, alias="EMBEDDING_BATCH_SIZE")
    embedding_device: Literal["cpu", "cuda", "mps", "auto"] = Field(
        default="auto",
        alias="EMBEDDING_DEVICE",
    )

    # RAG
    retrieval_top_k: int = Field(default=5, alias="RETRIEVAL_TOP_K")
    train_split_ratio: float = Field(default=0.8, alias="TRAIN_SPLIT_RATIO")

    # Paths
    dataset_path: Path = Field(
        default=PROJECT_ROOT / "dataset" / "emails.csv",
        alias="DATASET_PATH",
    )
    embeddings_dir: Path = Field(
        default=PROJECT_ROOT / "embeddings" / "store",
        alias="EMBEDDINGS_DIR",
    )
    reports_dir: Path = Field(
        default=PROJECT_ROOT / "reports",
        alias="REPORTS_DIR",
    )
    cache_dir: Path = Field(
        default=PROJECT_ROOT / "cache",
        alias="CACHE_DIR",
    )
    logs_dir: Path = Field(
        default=PROJECT_ROOT / "logs",
        alias="LOGS_DIR",
    )

    # API
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Evaluation weights (must sum to 1.0)
    weight_semantic: float = 0.25
    weight_intent: float = 0.20
    weight_completeness: float = 0.15
    weight_tone: float = 0.10
    weight_hallucination: float = 0.10
    weight_grammar: float = 0.05
    weight_readability: float = 0.05
    weight_retrieval: float = 0.05
    weight_bleu: float = 0.025
    weight_rouge: float = 0.025

    # Offline / demo mode when no API key is present
    allow_offline_mode: bool = Field(default=True, alias="ALLOW_OFFLINE_MODE")

    @property
    def has_openai_key(self) -> bool:
        key = (self.openai_api_key or "").strip()
        if not key:
            return False
        placeholders = {
            "sk-your-key-here",
            "sk-xxx",
            "changeme",
            "your-api-key",
        }
        if key.lower() in placeholders or key.endswith("your-key-here"):
            return False
        return True

    def ensure_directories(self) -> None:
        """Create required directories if they do not exist."""
        for path in (
            self.embeddings_dir,
            self.reports_dir,
            self.cache_dir,
            self.logs_dir,
            self.dataset_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def metric_weights(self) -> dict[str, float]:
        """Return evaluation metric weights."""
        return {
            "semantic_similarity": self.weight_semantic,
            "intent_preservation": self.weight_intent,
            "completeness": self.weight_completeness,
            "tone_matching": self.weight_tone,
            "hallucination": self.weight_hallucination,
            "grammar": self.weight_grammar,
            "readability": self.weight_readability,
            "retrieval_quality": self.weight_retrieval,
            "bleu": self.weight_bleu,
            "rouge_l": self.weight_rouge,
        }


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    settings = Settings()
    settings.ensure_directories()
    return settings


def reload_settings() -> Settings:
    """Clear settings cache and reload from environment."""
    get_settings.cache_clear()
    return get_settings()
