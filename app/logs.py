"""Logging for the whole project. Set LOG_LEVEL in .env:

INFO  (default) one line per step, so you can follow a request from start to finish
DEBUG           also the details: questions, search results, scores, the prompt and the raw reply
"""
import logging
import os
import time
from contextvars import ContextVar

from . import config  # noqa: F401  (loads .env, so LOG_LEVEL can be set there)

log = logging.getLogger("rag")
# Marks every line of one request, so requests running at the same time can be told apart.
request_id = ContextVar("request_id", default="-")


def _add_request_id(record):
    record.request_id = request_id.get()
    return True


def setup():
    """Call once from each entry point: the web app, ingest and evals."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s [%(request_id)s] %(module)s.%(funcName)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for handler in logging.getLogger().handlers:
        handler.addFilter(_add_request_id)
    # Only our own logger goes to DEBUG; the libraries would drown out the flow.
    log.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())


def ms_since(started):
    """Milliseconds since a time.perf_counter() reading."""
    return int((time.perf_counter() - started) * 1000)


def preview(text, limit=100):
    """One short line of a longer text."""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "..."
