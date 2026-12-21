import psycopg
from ingest.load_raw import DATA_DIR, DSN, load

def counts(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT (SELECT count(*) FROM raw.products), (SELECT count(*) FROM raw.reviews)")
        return cur.fetchone()

def test_loading_twice_is_idempotent():
    with psycopg.connect(DSN) as conn:
        args = (f"{DATA_DIR}/All_Beauty.jsonl.gz", f"{DATA_DIR}/meta_All_Beauty.jsonl.gz", 1000)
        load(conn, *args)
        first = counts(conn)
        load(conn, *args)
        assert counts(conn) == first
