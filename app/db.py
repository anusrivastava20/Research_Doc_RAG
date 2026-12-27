"""Opens the database connection, and retries for a while when the network or DNS drops out."""
import time

import psycopg

from . import config
from .logs import log

RETRY_SECONDS = 12
PAUSE_SECONDS = 1.5


def connect():
    started = time.monotonic()
    while True:
        try:
            return psycopg.connect(config.DATABASE_URL, autocommit=True, connect_timeout=10)
        except psycopg.OperationalError as error:
            reason = str(error).strip().splitlines()[0]
            if time.monotonic() - started >= RETRY_SECONDS:
                log.error("giving up on the database: %s", reason)
                raise
            log.warning("can't reach the database, trying again: %s", reason)
            time.sleep(PAUSE_SECONDS)
