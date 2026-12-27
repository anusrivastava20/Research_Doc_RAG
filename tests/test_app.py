"""Runs without paid AI calls: the models are faked, the database is real.

Set TEST_DATABASE_URL to an empty Postgres with pgvector. The tests clear its tables.
"""
import hashlib
import os
import re
from types import SimpleNamespace as NS

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import config, db as database, ingest, main, models, rag
from app.chunking import MAX_CHARS, chunk

URL = os.environ.get("TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")


def words(text):
    return set(re.findall(r"[a-z]{4,}", text.lower()))


def fake_embed(texts, input_type):
    out = []
    for t in texts:
        v = [0.0] * 1024
        v[0] = 0.01
        for w in words(t):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 1024] += 1.0
        out.append(v)
    return out


def fake_rerank(question, texts, top_k):
    scored = [(i, len(words(question) & words(t))) for i, t in enumerate(texts)]
    return sorted(scored, key=lambda s: -s[1])[:top_k]


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", URL)
    monkeypatch.setattr(models, "embed", fake_embed)
    monkeypatch.setattr(models, "rerank", fake_rerank)
    monkeypatch.setattr(models, "generate", lambda s, p: ("Covered up to INR 40,000 per eye [1].", "end_turn", 1000, 100))
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute((config.ROOT / "schema.sql").read_text())
        conn.execute("TRUNCATE documents, chunks, query_log")
        ingest.ingest_file(conn, config.ROOT / "tests" / "data" / "sample-policy.md")
        yield conn


@pytest.fixture
def web(db):
    return TestClient(main.app)


def ask(web, question="Is cataract treatment covered?", ip="1.1.1.1"):
    return web.post("/api/ask", json={"question": question}, headers={"x-forwarded-for": ip})


def test_chunks_respect_the_limit_and_keep_all_text():
    text = "\n\n".join(f"Clause {i}. " + "word " * 60 for i in range(40)) + "\n\n" + "x" * 5000
    parts = chunk(text)
    assert all(len(p) <= MAX_CHARS for p in parts)
    assert all(any(f"Clause {i}." in p for p in parts) for i in range(40))
    assert chunk("  \n\n ") == []


def test_pdf_line_breaks_are_repaired():
    assert chunk("retrieval sys-\ntems use\ntwo stages") == ["retrieval systems use two stages"]


def test_fusion_prefers_chunks_found_by_both_searches():
    assert rag.fuse([1, 2, 3], [3, 4])[0] == 3


@pytest.mark.parametrize("finish, content, expected", [
    ("stop", "Yes [1].", ("Yes [1].", "end_turn", 900, 40)),
    ("stop", "A 24\u2011month wait\u30101\u3011 or \u30101, 2\u3011\u30103\u2020L5-L9\u3011.", ("A 24-month wait[1] or [1][2][3].", "end_turn", 900, 40)),
    ("length", None, ("", "length", 900, 40)),
])
def test_groq_replies_are_translated(monkeypatch, finish, content, expected):
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return NS(choices=[NS(finish_reason=finish, message=NS(content=content))],
                  usage=NS(prompt_tokens=900, completion_tokens=40))
    monkeypatch.setattr(config, "ANSWER_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(models, "_groq", lambda: NS(chat=NS(completions=NS(create=create))))
    assert models.generate("rules", "question") == expected
    assert [m["content"] for m in sent["messages"]] == ["rules", "question"]


def test_claude_models_go_to_claude(monkeypatch):
    msg = NS(content=[NS(type="text", text="Yes [1].")], stop_reason="end_turn",
             usage=NS(input_tokens=900, output_tokens=40))
    monkeypatch.setattr(config, "ANSWER_MODEL", "claude-haiku-5-5")
    monkeypatch.setattr(models, "_claude", lambda: NS(messages=NS(create=lambda **k: msg)))
    assert models.generate("rules", "question") == ("Yes [1].", "end_turn", 900, 40)


def test_ingest_waits_for_the_rate_limit_and_keeps_order(monkeypatch):
    calls, sleeps = [], []

    def embed(texts, input_type):
        calls.append(texts)
        if len(calls) == 2:
            raise models.RateLimited("slow down")
        return [t.upper() for t in texts]
    monkeypatch.setattr(models, "embed", embed)
    monkeypatch.setattr(ingest.time, "sleep", sleeps.append)
    texts = [f"t{i}" for i in range(ingest.BATCH + 3)]
    assert ingest.embed_all(NS(execute=lambda sql: None), texts) == [t.upper() for t in texts]
    assert sleeps == [ingest.WAIT_SECONDS] and calls[1] == calls[2]


def test_ingest_gives_up_when_the_limit_never_clears(monkeypatch):
    def embed(texts, input_type):
        raise models.RateLimited("slow down")
    monkeypatch.setattr(models, "embed", embed)
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    with pytest.raises(models.RateLimited):
        ingest.embed_all(None, ["a"])


def test_database_connection_is_retried(monkeypatch):
    tries = []

    def connect(*args, **kwargs):
        tries.append(1)
        if len(tries) < 3:
            raise psycopg.OperationalError("failed to resolve host")
        return "connection"
    monkeypatch.setattr(database.psycopg, "connect", connect)
    monkeypatch.setattr(database.time, "sleep", lambda s: None)
    assert database.connect() == "connection" and len(tries) == 3


def test_unreachable_database_gives_a_clear_message(monkeypatch):
    def connect(*args, **kwargs):
        raise psycopg.OperationalError("failed to resolve host 'secret-host'")
    monkeypatch.setattr(database.psycopg, "connect", connect)
    monkeypatch.setattr(database, "RETRY_SECONDS", 0)
    response = ask(TestClient(main.app))
    assert response.status_code == 503 and "database" in response.json()["detail"]
    assert "secret-host" not in response.text


@needs_db
def test_ingest_twice_changes_nothing_and_edits_replace(db, tmp_path):
    f = tmp_path / "a.md"
    f.write_text("first version")
    assert ingest.ingest_file(db, f).startswith("loaded")
    assert ingest.ingest_file(db, f) == "unchanged"
    f.write_text("second version")
    ingest.ingest_file(db, f)
    rows = db.execute("SELECT content FROM chunks JOIN documents d ON d.id = document_id WHERE d.name = 'a.md'").fetchall()
    assert rows == [("second version",)]


@needs_db
def test_answer_has_sources_and_is_logged(web, db):
    data = ask(web).json()
    assert data["status"] == "answered"
    assert "Cataract" in data["sources"][0]["excerpt"]
    assert db.execute("SELECT status, input_tokens, cost_usd FROM query_log").fetchone()[:2] == ("answered", 1000)


@needs_db
@pytest.mark.parametrize("reply, stop, status", [
    ("NOT_FOUND", "end_turn", "not_found"),
    ("It is covered [9].", "end_turn", "ungrounded"),
    ("It is covered.", "end_turn", "ungrounded"),
    ("It is cov", "max_tokens", "error"),
    ("", "refusal", "error"),
])
def test_unsafe_replies_never_reach_the_user(web, monkeypatch, reply, stop, status):
    monkeypatch.setattr(models, "generate", lambda s, p: (reply, stop, 10, 10))
    data = ask(web).json()
    assert data["status"] == status and data["sources"] == []
    assert "covered" not in data["answer"]


@needs_db
def test_hourly_limit_is_per_visitor(web, monkeypatch):
    monkeypatch.setattr(config, "QUESTIONS_PER_HOUR", 2)
    assert [ask(web).status_code for _ in range(3)] == [200, 200, 429]
    assert ask(web, ip="2.2.2.2").status_code == 200


@needs_db
def test_daily_budget_stops_spending(web, monkeypatch):
    monkeypatch.setattr(config, "DAILY_BUDGET_USD", 0.0001)
    assert [ask(web).status_code for _ in range(2)] == [200, 503]


@needs_db
def test_provider_failure_is_logged_and_hidden(web, db, monkeypatch):
    def boom(*a):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(models, "generate", boom)
    response = ask(web)
    assert response.status_code == 502 and "secret" not in response.text
    assert db.execute("SELECT status FROM query_log").fetchone() == ("error",)


@needs_db
def test_odd_questions_do_not_break_search(web):
    for q in ["the of and", "a & b | !c :*", "'; DROP TABLE chunks; --"]:
        assert ask(web, q).status_code == 200
