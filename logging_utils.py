"""Logging utilities for the Email AI system."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from config import get_settings


def setup_logging(name: str | None = None) -> logging.Logger:
    """Configure and return a logger with console and file handlers."""
    settings = get_settings()
    settings.ensure_directories()

    logger = logging.getLogger(name or "email_ai")
    if logger.handlers:
        return logger

    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(formatter)
    logger.addHandler(console)

    log_file = settings.logs_dir / "email_ai.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger
