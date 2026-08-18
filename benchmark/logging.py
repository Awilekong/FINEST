"""Loguru configuration with a standard-library logging bridge."""

from __future__ import annotations

import inspect
import logging
import sys
from typing import ClassVar

from loguru import logger


class InterceptHandler(logging.Handler):
    """Forward standard ``logging`` records to Loguru."""

    _logging_file: ClassVar[str] = logging.__file__ or ""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame = inspect.currentframe()
        depth = 0
        while frame is not None and (
            depth == 0 or frame.f_code.co_filename == self._logging_file
        ):
            frame = frame.f_back
            depth += 1
        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


_configured = False


def configure_logging(level: str | int = "INFO") -> None:
    """Configure one concise stderr sink and intercept dependency logs once."""
    global _configured
    if _configured:
        return

    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | <cyan>{name}</cyan> - "
            "<level>{message}</level>"
        ),
        colorize=None,
        backtrace=False,
        diagnose=False,
        enqueue=False,
    )
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    _configured = True


__all__ = ["configure_logging", "logger"]
