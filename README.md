# Paper assistant

A small RAG app that answers questions about building RAG systems and cites the page each answer came from.

**How it works:** documents are chunked, embedded and stored in Postgres with pgvector. A question runs a vector search and a keyword search, the two lists are fused, a reranker keeps the best 5 chunks, and the model named in `ANSWER_MODEL` answers from those only (GPT-OSS 120B on Groq by default, or a Claude model). Code then checks the citations before anything is shown.

| | What happens | When |
| --- | --- | --- |
| **One-time** | Read, split, embed and save each document | Once per document, again if the file changes |
| **Online** | Check limits, search, rerank, answer, check citations, log | Every question |

![High-level design: a one-time path loads the paper into Postgres; an online path searches it and answers each question](diagrams/high-level-design.png)

**[See all the diagrams](diagrams/README.md)**: flow, sequence, system and data flow.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
# create a .env file here first: see Settings below
curl -L -o docs/engineering-the-rag-stack.pdf https://arxiv.org/pdf/2601.05264v1
python -m app.ingest docs     # load the paper; safe to run again; takes a few minutes on Voyage's lowest limit
uvicorn app.main:app --reload # open http://localhost:8000
python -m evals.run           # score it on the golden questions
```

Tests use fake models and a real database, so they cost nothing:

```bash
docker run -d -p 5433:5432 -e POSTGRES_PASSWORD=test pgvector/pgvector:pg17
TEST_DATABASE_URL=postgresql://postgres:test@localhost:5433/postgres python -m pytest -q
```

The tests clear the tables they use. Never point `TEST_DATABASE_URL` at your real database.

## Settings

Put these in a file called `.env` in the project folder, one `NAME=value` per line. Never commit it.

| Name | Needed? | What it is |
| --- | --- | --- |
| `DATABASE_URL` | Yes | Postgres with pgvector, such as a Neon connection string |
| `VOYAGE_API_KEY` | Yes | Embeddings and reranking |
| `GROQ_API_KEY` | For Groq models | Writes the answers by default |
| `ANTHROPIC_API_KEY` | For Claude models | Used when `ANSWER_MODEL` starts with `claude-` |
| `ANSWER_MODEL` | No | Default `openai/gpt-oss-120b`. The model must have a price in `app/config.py`, or the app won't start |
| `DAILY_BUDGET_USD` | No | Default `0.50` |
| `QUESTIONS_PER_HOUR` | No | Per visitor, default `20` |
| `IP_SALT` | Recommended | Any long random text; mixed into visitors' IP addresses before they are hashed |
| `LOG_LEVEL` | No | `INFO` (default) or `DEBUG` |

## Look at the data

Run these in your database's SQL editor. In Neon, use **Run**: "Explain" shows the query plan, not the rows.

```sql
-- Loaded documents and their chunk counts
SELECT d.name, count(c.id) AS chunks
FROM documents d LEFT JOIN chunks c ON c.document_id = d.id GROUP BY d.name;

-- Latest questions
SELECT created_at, question, status, chunk_ids, cost_usd, latency_ms
FROM query_log ORDER BY id DESC LIMIT 20;
```

A document appears only once all of it has been embedded.

## Follow the flow in the logs

Every step logs a line to the terminal: `time level [request id] file.function: message`. All lines of one question share a request id.

```bash
uvicorn app.main:app --reload                   # INFO: one line per step
LOG_LEVEL=DEBUG uvicorn app.main:app --reload   # also search results, scores, the full prompt and the raw reply
LOG_LEVEL=DEBUG python -m app.ingest docs       # works for ingest and evals too
```

You can also put `LOG_LEVEL=DEBUG` in `.env`. DEBUG prints visitors' questions, so use it on your own machine, not in production. The browser side logs to the developer console at the "Verbose" level.

## Where things are

| File | What it does |
| --- | --- |
| `app/chunking.py` | Splits text at paragraphs and sentences, with overlap |
| `app/ingest.py` | Loads documents; skips unchanged files and waits when Voyage's rate limit is hit |
| `app/rag.py` | Search, fusion, reranking, prompt and citation check |
| `app/models.py` | The only file that calls AI providers |
| `app/main.py` | Web API, rate limit, daily budget and logging |
| `app/db.py` | Connects to the database, with retries |
| `app/logs.py` | Log format, log level and request ids |
| `app/index.html` | The web page |
| `schema.sql` | Database tables, created by the first ingest |
| `evals/` | Golden questions and the scoring script |
| `tests/` | Tests with fake models and a real database |
| `diagrams/` | Architecture diagrams |

## If something goes wrong

| You see | What to do |
| --- | --- |
| `rate limit reached ... waiting 60 s` during ingest | Nothing; it carries on by itself |
| "Something went wrong while answering" | Check the terminal for the cause. Without a payment method, Voyage allows 3 requests a minute and each question uses 2, so wait a minute. The evals ask 13 questions in a row and need higher limits |
| `Add a price for ... in app/config.py` | Add the model to `PRICES`, or change `ANSWER_MODEL` |
| `No module named 'groq'` | Run `pip install -r requirements-dev.txt` again |
| `can't reach the database ... failed to resolve host` | Your DNS can't find the database. The app retries for about 12 seconds. If it keeps happening, switch to another DNS server, such as `8.8.8.8` |

## Known limits

- No login. The hourly limit relies on a header that a determined visitor can fake, so the daily budget is the real cost guard.
- The daily budget counts answer-model calls only, not Voyage. Set a spend limit with your providers too.
- Scanned PDFs need OCR first. Tables come through as plain text.
- Each question stands alone; there is no chat history.

## Source document

*Engineering the RAG Stack* by Dean Wampler, Dave Nielson and Alireza Seddighi, [arXiv:2601.05264](https://arxiv.org/abs/2601.05264), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The app splits it into chunks and shows excerpts.
