import hashlib
import json
import time
import uuid

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config, db, rag
from .logs import log, ms_since, request_id, setup

setup()
log.info("starting: answers by %s, embeddings by %s, reranking by %s",
         config.ANSWER_MODEL, config.EMBED_MODEL, config.RERANK_MODEL)
app = FastAPI(title="Paper assistant")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def client_key(request):
    """A salted hash, so the log never stores a visitor's IP address."""
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    ip = forwarded or (request.client.host if request.client else "unknown")
    return hashlib.sha256((config.IP_SALT + ip).encode()).hexdigest()[:16]


def check_limits(conn, client):
    recent, spent = conn.execute(
        """SELECT count(*) FILTER (WHERE client = %s AND created_at > now() - interval '1 hour'),
                  coalesce(sum(cost_usd) FILTER (WHERE created_at >= date_trunc('day', now())), 0)
           FROM query_log WHERE created_at > now() - interval '25 hours'""",
        (client,),
    ).fetchone()
    log.info("limits: %d/%d questions this hour, $%.4f/$%.2f spent today",
             recent, config.QUESTIONS_PER_HOUR, spent, config.DAILY_BUDGET_USD)
    if recent >= config.QUESTIONS_PER_HOUR:
        log.warning("hourly limit reached -> 429")
        raise HTTPException(429, "You've reached the hourly question limit. Please try again later.")
    if float(spent) >= config.DAILY_BUDGET_USD:
        log.warning("daily budget reached -> 503")
        raise HTTPException(503, "The demo has used its budget for today. Please come back tomorrow.")


@app.post("/api/ask")
def ask(body: Ask, request: Request):
    started = time.perf_counter()
    request_id.set(uuid.uuid4().hex[:8])
    log.info("question received (%d chars)", len(body.question))
    log.debug("question: %s", body.question)
    client = client_key(request)
    try:
        connection = db.connect()
    except psycopg.OperationalError:
        raise HTTPException(503, "Can't reach the database right now. Please try again in a minute.") from None
    with connection as conn:
        check_limits(conn, client)
        failed = False
        try:
            result = rag.answer(conn, body.question)
        except Exception:
            log.exception("answer failed")
            failed = True
            result = {"status": "error", "chunk_ids": [], "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        latency = ms_since(started)
        conn.execute(
            """INSERT INTO query_log (client, question, status, chunk_ids, input_tokens, output_tokens,
                                      cost_usd, latency_ms) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
            (client, body.question, result["status"], result["chunk_ids"], result["input_tokens"],
             result["output_tokens"], result["cost_usd"], latency),
        )
    log.debug("saved to query_log")
    log.info("finished: %s", json.dumps({"status": result["status"], "latency_ms": latency, "cost_usd": result["cost_usd"],
                         "chunk_ids": result["chunk_ids"]}))
    if failed:
        raise HTTPException(502, "Something went wrong while answering. Please try again.")
    return {k: result[k] for k in ("status", "answer", "sources")}


@app.get("/healthz")
def health():
    return {"ok": True}


@app.get("/")
def home():
    return FileResponse(config.ROOT / "app" / "index.html")
