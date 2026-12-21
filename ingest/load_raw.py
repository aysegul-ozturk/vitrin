"""Idempotent loader: Amazon Reviews 2023 jsonl.gz -> Postgres raw schema."""
import gzip, json, os, sys
import psycopg
from psycopg.types.json import Jsonb

# All can be overridden for tests/CI (e.g. VITRIN_DATA_DIR=data/sample).
DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
DATA_DIR = os.environ.get("VITRIN_DATA_DIR", "data")
# Amazon Reviews 2023 category; files are <CATEGORY>.jsonl.gz and meta_<CATEGORY>.jsonl.gz
CATEGORY = os.environ.get("VITRIN_CATEGORY", "Video_Games")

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
-- Which category the raw tables hold, so two categories never get mixed.
CREATE TABLE IF NOT EXISTS raw.load_meta (
    category TEXT PRIMARY KEY
);
"""

def read_jsonl(path, limit=None):
    with gzip.open(path, "rt") as f:
        for n, line in enumerate(f):
            if limit is not None and n >= limit:
                return
            yield json.loads(line)

def paths(category=CATEGORY, data_dir=DATA_DIR):
    return f"{data_dir}/{category}.jsonl.gz", f"{data_dir}/meta_{category}.jsonl.gz"

def check_category(cur, category):
    cur.execute("SELECT category FROM raw.load_meta")
    loaded = [row[0] for row in cur.fetchall()]
    if loaded and loaded != [category]:
        sys.exit(f"raw already holds {loaded[0]}; run `make reset` before loading {category}.")
    cur.execute("INSERT INTO raw.load_meta VALUES (%s) ON CONFLICT DO NOTHING", (category,))

def load(conn, reviews_path, meta_path, limit=None, category=CATEGORY):
    with conn.cursor() as cur:
        cur.execute(DDL)
        check_category(cur, category)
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
        load(conn, *paths(), limit)
