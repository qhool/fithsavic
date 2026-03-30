from __future__ import annotations

import logging

from src.logging_utils import (
    APP_LOGGER_NAME,
    configure_logging,
    get_logger,
    refresh_logging_from_env,
)


def test_logging_respects_env_var(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    logger = refresh_logging_from_env()
    child = get_logger("speech.renderer")

    assert logger.name == APP_LOGGER_NAME
    assert logger.level == logging.DEBUG
    assert child.getEffectiveLevel() == logging.DEBUG


def test_logging_invalid_env_var_falls_back_to_warning(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "definitely-not-a-level")

    logger = refresh_logging_from_env()

    assert logger.level == logging.WARNING


def test_configure_logging_accepts_explicit_level():
    logger = configure_logging("ERROR")

    assert logger.level == logging.ERROR
