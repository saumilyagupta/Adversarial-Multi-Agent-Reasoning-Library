# tests/test_logging.py
import logging

from amar.observability.logging import get_logger


def test_get_logger_namespaced():
    log = get_logger("agent")
    assert log.name == "amar.agent"


def test_library_does_not_configure_root(caplog):
    # Library must not attach handlers to the root logger on import.
    root = logging.getLogger()
    before = list(root.handlers)
    get_logger("x").info("hello")
    assert list(root.handlers) == before
