"""
src.utils.logging_utils
=======================
Project-wide logging configuration.

Call ``setup_logging()`` once at the top of a notebook or script before
importing project modules.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Default log level — single-consumer default lives here, not in config.py.
# Override per-call via the `level=` argument.
DEFAULT_LOG_LEVEL = "INFO"


def setup_logging(
    level: str | None = None,
    log_file: Path | None = None,
    fmt: str = "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
) -> None:
    """Configure root logger with console and optional file handler.

    Parameters
    ----------
    level    : log level string ('DEBUG', 'INFO', etc.). Defaults to
               ``DEFAULT_LOG_LEVEL`` ("INFO") when not set.
    log_file : optional file path; logs to stdout only if None
    fmt      : log message format string
    """
    level = level or DEFAULT_LOG_LEVEL
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(level=numeric_level, format=fmt, handlers=handlers, force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
