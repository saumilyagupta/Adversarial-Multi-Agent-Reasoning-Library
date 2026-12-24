# amar/observability/logging.py
"""Library logging. Emits under the 'amar' namespace. Does NOT configure
root logging — applications own that."""

import logging


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(f"amar.{name}")
    if not any(isinstance(h, logging.NullHandler) for h in logger.handlers):
        logger.addHandler(logging.NullHandler())
    return logger
