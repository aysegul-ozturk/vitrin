"""Idempotent loader: Amazon Reviews 2023 jsonl.gz -> Postgres raw schema."""
import gzip, json, os, sys
import psycopg
from psycopg.types.json import Jsonb

# Both can be overridden for tests/CI (e.g. VITRIN_DATA_DIR=data/sample).
DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
DATA_DIR = os.environ.get("VITRIN_DATA_DIR", "data")

DDL = """
CREATE SCHEMA IF NOT EXISTS raw;
CREATE TABLE IF NOT EXISTS raw.products (
    parent_asin TEXT PRIMARY KEY,
    payload     JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS raw.reviews (
    user_id     TEXT   NOT NULL,
    parent_asin TEXT   NOT NULL,
    ts_ms       BIGINT NOT NULL,
    payload     JSONB  NOT NULL,
    PRIMARY KEY (user_id, parent_asin, ts_ms)
);
"""

def read_jsonl(path, limit=None):
    with gzip.open(path, "rt") as f:
        for n, line in enumerate(f):
            if limit is not None and n >= limit:
                return
            yield json.loads(line)

def load(conn, reviews_path, meta_path, limit=None):
    with conn.cursor() as cur:
        cur.execute(DDL)
        cur.executemany(
            "INSERT INTO raw.products VALUES (%s, %s) ON CONFLICT DO NOTHING",
            ((r["parent_asin"], Jsonb(r)) for r in read_jsonl(meta_path, limit)),
        )
        cur.executemany(
            "INSERT INTO raw.reviews VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
            ((r["user_id"], r["parent_asin"], r["timestamp"], Jsonb(r))
             for r in read_jsonl(reviews_path, limit)),
        )
    conn.commit()

if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    with psycopg.connect(DSN) as conn:
        load(conn, f"{DATA_DIR}/All_Beauty.jsonl.gz", f"{DATA_DIR}/meta_All_Beauty.jsonl.gz", limit)
