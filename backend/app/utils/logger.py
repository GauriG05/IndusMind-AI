"""Logging configuration for IndusMind AI."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


def get_logger(
    name: str,
    log_level: str | None = None,
    log_file: Path | None = None,
) -> logging.Logger:
    """Return a configured logger without attaching duplicate handlers."""
    logger = logging.getLogger(name)
    resolved_level = (log_level or os.getenv("LOG_LEVEL", "INFO")).upper()
    level = getattr(logging, resolved_level, logging.INFO)
    logger.setLevel(level)

    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger
