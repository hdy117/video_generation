"""Tests for the loguru-based get_logger helper."""

from __future__ import annotations

import pytest

import vg.utils.logging as logging_mod
from vg.utils import get_logger


@pytest.fixture(autouse=True)
def _reset_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logging_mod, "_configured", False)
    yield
    monkeypatch.setattr(logging_mod, "_configured", False)


def test_logger_writes_name_and_message(capsys: pytest.CaptureFixture[str]) -> None:
    logger = get_logger("vg.train")

    logger.info("hello world")

    captured = capsys.readouterr().err
    assert "vg.train" in captured
    assert "INFO" in captured
    assert "hello world" in captured


def test_default_logger_name_is_vg(capsys: pytest.CaptureFixture[str]) -> None:
    logger = get_logger()

    logger.warning("careful")

    captured = capsys.readouterr().err
    assert "| vg |" in captured
    assert "careful" in captured


def test_loggers_keep_their_own_names(capsys: pytest.CaptureFixture[str]) -> None:
    get_logger("a").info("first")
    get_logger("b").info("second")

    lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert any("a" in line and "first" in line for line in lines)
    assert any("b" in line and "second" in line for line in lines)


def test_default_level_hides_debug(capsys: pytest.CaptureFixture[str]) -> None:
    logger = get_logger("vg.dim")

    logger.debug("invisible")
    logger.info("visible")

    captured = capsys.readouterr().err
    assert "invisible" not in captured
    assert "visible" in captured


def test_level_can_be_set_with_env_variable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("VG_LOG_LEVEL", "DEBUG")

    get_logger("vg.debug").debug("now visible")

    assert "now visible" in capsys.readouterr().err


def test_get_logger_is_idempotent(capsys: pytest.CaptureFixture[str]) -> None:
    get_logger("vg.one").info("only once")

    captured = capsys.readouterr().err
    assert captured.count("only once") == 1
