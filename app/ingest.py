"""Load documents: python -m app.ingest docs/

Safe to run twice: an unchanged file is skipped, and a changed file replaces its old chunks.
"""
import hashlib
import sys
import time
from pathlib import Path

import psycopg
from pypdf import PdfReader

from . import config, models
from .chunking import chunk
from .logs import log, ms_since, setup

BATCH = 16  # small enough for Voyage's limit without a payment method: 10K tokens a minute
WAIT_SECONDS = 60
MAX_WAITS = 5  # per batch


def read_pages(path):
    if path.suffix.lower() == ".pdf":
        pages = [(i, page.extract_text() or "") for i, page in enumerate(PdfReader(path).pages, 1)]
    else:
        pages = [(1, path.read_text(encoding="utf-8"))]
    log.info("step 1/4 read %s: %d page(s), %d chars", path.name, len(pages), sum(len(t) for _, t in pages))
    empty = [i for i, text in pages if not text.strip()]
    if empty:
        log.warning("%s: no text on page(s) %s", path.name, empty)
    return pages


def embed_all(conn, texts):
    """Embed in batches. When the provider's rate limit is hit, wait a minute and carry on."""
    vectors = []
    for i in range(0, len(texts), BATCH):
        for waits in range(MAX_WAITS + 1):
            try:
                vectors += models.embed(texts[i:i + BATCH], "document")
                break
            except models.RateLimited:
                if waits == MAX_WAITS:
                    raise
                log.warning("rate limit reached with %d/%d chunks embedded, waiting %d s",
                            len(vectors), len(texts), WAIT_SECONDS)
                time.sleep(WAIT_SECONDS)
        conn.execute("SELECT 1")  # keep the idle database connection open during a slow load
        log.info("embedded %d/%d chunks", len(vectors), len(texts))
    return vectors


def ingest_file(conn, path):
    started = time.perf_counter()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    row = conn.execute("SELECT sha256 FROM documents WHERE name = %s", (path.name,)).fetchone()
    if row and row[0] == digest:
        log.info("%s: same sha256 as last time, skipping", path.name)
        return "unchanged"

    log.info("%s: %s", path.name, "changed, replacing its old chunks" if row else "new document")

    # Postgres text cannot hold NUL characters, which some PDFs contain.
    rows = [(page, c) for page, text in read_pages(path) for c in chunk(text.replace("\x00", ""))]
    if not rows:
        return "skipped: no text found (a scanned PDF needs OCR first)"
    log.info("step 2/4 split into %d chunks", len(rows))
    log.info("step 3/4 embed the chunks, %d at a time", BATCH)
    vectors = embed_all(conn, [c for _, c in rows])

    log.info("step 4/4 save to the database")
    # One transaction: readers see the old version or the new one, never half of each.
    with conn.transaction():
        conn.execute("DELETE FROM documents WHERE name = %s", (path.name,))
        doc_id = conn.execute(
            "INSERT INTO documents (name, sha256) VALUES (%s, %s) RETURNING id", (path.name, digest)
        ).fetchone()[0]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, page, content, embedding) VALUES (%s, %s, %s, %s::vector)",
                [(doc_id, page, text, str(v)) for (page, text), v in zip(rows, vectors, strict=True)],
            )
    log.info("%s: done in %d ms", path.name, ms_since(started))
    return f"loaded {len(rows)} chunks"


def main(folder):
    log.info("connecting to the database, then loading files from %s", folder)
    with psycopg.connect(config.DATABASE_URL, autocommit=True) as conn:
        conn.execute((config.ROOT / "schema.sql").read_text())
        for path in sorted(Path(folder).iterdir()):
            if path.suffix.lower() in {".pdf", ".md", ".txt"}:
                print(f"{path.name}: {ingest_file(conn, path)}")
            else:
                log.debug("ignoring %s: not a .pdf, .md or .txt file", path.name)


if __name__ == "__main__":
    setup()
    main(sys.argv[1] if len(sys.argv) > 1 else "docs")
