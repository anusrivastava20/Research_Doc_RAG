CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id     bigserial PRIMARY KEY,
    name   text UNIQUE NOT NULL,
    sha256 text NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page        int NOT NULL,
    content     text NOT NULL,
    embedding   vector(1024) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);
-- No vector index on purpose: a few thousand chunks scan exactly in milliseconds.
-- Add an HNSW index when the collection grows and search gets slow.

CREATE TABLE IF NOT EXISTS query_log (
    id            bigserial PRIMARY KEY,
    created_at    timestamptz NOT NULL DEFAULT now(),
    client        text NOT NULL,
    question      text NOT NULL,
    status        text NOT NULL,
    chunk_ids     bigint[] NOT NULL DEFAULT '{}',
    input_tokens  int NOT NULL DEFAULT 0,
    output_tokens int NOT NULL DEFAULT 0,
    cost_usd      numeric(12, 8) NOT NULL DEFAULT 0,
    latency_ms    int NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS query_log_created ON query_log (created_at);
