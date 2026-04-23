"""Project logging setup."""

from __future__ import annotations

import logging


def get_logger(name: str = "bdc2026") -> logging.Logger:
    """Return a logger configured with a compact console formatter."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger
