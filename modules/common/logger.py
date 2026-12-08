"""Centralized logging configuration."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logging(
    logs_dir: Path | str = "logs",
    log_level: str = "INFO",
    log_filename: str = "surveillance.log",
) -> logging.Logger:
    """Configure root console and rotating file logging once."""
    log_path = Path(logs_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    target_file = log_path / log_filename

    level = getattr(logging, log_level.upper(), logging.INFO)
    root_logger = logging.getLogger("surveillance")
    root_logger.setLevel(level)

    if root_logger.handlers:
        return root_logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        target_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    root_logger.propagate = False
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the surveillance namespace."""
    return logging.getLogger(f"surveillance.{name}")
