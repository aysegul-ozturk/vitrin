"""Load saved item vectors into Postgres (pgvector) and index them.

    python -m embed.load text_title
    python -m embed.load text_full
    python -m embed.load image_clip

Creates features.<name>(parent_asin, embedding vector(d)), replaces its
contents, and builds an HNSW index for cosine distance. HNSW is an
approximate nearest-neighbour graph: queries visit a small part of the
graph instead of comparing against all 137k vectors. Rerunning replaces
the table, so the step is idempotent.
"""
import os
import sys
import time

import psycopg

from embed.build import NAMES, load_saved

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
SCHEMA = "features"


def to_pgvector(vec):
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def load_vectors(conn, table, ids, vectors, schema=SCHEMA):
    dim = vectors.shape[1]
    conn.execute("create extension if not exists vector")
    conn.execute(f"create schema if not exists {schema}")
    conn.execute(f"drop table if exists {schema}.{table}")
    conn.execute(f"create table {schema}.{table} (parent_asin text primary key, embedding vector({dim}) not null)")
    with conn.cursor() as cur, cur.copy(f"copy {schema}.{table} (parent_asin, embedding) from stdin") as copy:
        for asin, vec in zip(ids, vectors):
            copy.write_row((asin, to_pgvector(vec)))
    # A parallel HNSW build keeps the graph in shared memory, and Docker
    # gives containers only 64 MB of /dev/shm by default ("could not resize
    # shared memory segment ... No space left on device"). Build serially:
    # the graph for ~137k vectors fits in 512 MB of local memory.
    conn.execute("set max_parallel_maintenance_workers = 0")
    conn.execute("set maintenance_work_mem = '512MB'")
    conn.execute(
        f"create index on {schema}.{table} using hnsw (embedding vector_cosine_ops) "
        "with (m = 16, ef_construction = 64)"
    )
    conn.execute(f"analyze {schema}.{table}")


def main(argv):
    if len(argv) != 1 or argv[0] not in NAMES:
        print(__doc__)
        sys.exit(1)
    name = argv[0]
    ids, vectors = load_saved(name)
    start = time.time()
    with psycopg.connect(DSN) as conn:
        load_vectors(conn, name, ids, vectors)
    print(f"loaded {len(ids)} vectors into {SCHEMA}.{name} with HNSW index in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1:])
