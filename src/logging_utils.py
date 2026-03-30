from __future__ import annotations

import logging
import os


APP_LOGGER_NAME = "fithsavic"
LOG_LEVEL_ENV_VAR = "LOG_LEVEL"
DEFAULT_LOG_LEVEL = "WARNING"

_HANDLER_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"


def _parse_log_level(level: str | int | None) -> int:
    if level is None:
        level = os.environ.get(LOG_LEVEL_ENV_VAR, DEFAULT_LOG_LEVEL)

    if isinstance(level, int):
        return level

    normalized = str(level).strip().upper()
    if not normalized:
        normalized = DEFAULT_LOG_LEVEL

    named = logging.getLevelName(normalized)
    if isinstance(named, int):
        return named

    try:
        return int(normalized)
    except ValueError:
        return logging.WARNING


def configure_logging(level: str | int | None = None) -> logging.Logger:
    logger = logging.getLogger(APP_LOGGER_NAME)
    parsed_level = _parse_log_level(level)
    logger.setLevel(parsed_level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_HANDLER_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False

    for handler in logger.handlers:
        handler.setLevel(parsed_level)

    return logger


def refresh_logging_from_env() -> logging.Logger:
    return configure_logging()


def get_logger(name: str | None = None) -> logging.Logger:
    configure_logging()
    if not name:
        return logging.getLogger(APP_LOGGER_NAME)

    normalized_name = name
    if normalized_name.startswith("src."):
        normalized_name = normalized_name[4:]
    if normalized_name.startswith(f"{APP_LOGGER_NAME}."):
        return logging.getLogger(normalized_name)
    return logging.getLogger(f"{APP_LOGGER_NAME}.{normalized_name}")
