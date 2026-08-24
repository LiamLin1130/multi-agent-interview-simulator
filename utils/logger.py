from __future__ import annotations

import logging
import sys


def get_logger(name: str = "interview-sim", level: int = logging.INFO) -> logging.Logger:
    """
    Return a configured logger.  Multiple calls with the same name
    return the same logger instance.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(level)
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(level)
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger
