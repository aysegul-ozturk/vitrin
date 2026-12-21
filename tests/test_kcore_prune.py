"""Tests for the kcore_prune dbt macro, run through `dbt run-operation`.

dbt unit tests don't execute post-hooks, so the pruning loop is tested
here on small tables built in a scratch schema.
"""
import json
import shutil
import subprocess
from pathlib import Path

import psycopg
import pytest

from ingest.load_raw import DSN

DBT_DIR = Path(__file__).resolve().parents[1] / "dbt"
SCHEMA = "test_kcore"


def prune(rows, user_min, item_min):
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {SCHEMA}")
        conn.execute(f"CREATE TABLE {SCHEMA}.t (user_id text, parent_asin text)")
        with conn.cursor() as cur:
            cur.executemany(f"INSERT INTO {SCHEMA}.t VALUES (%s, %s)", rows)
    args = json.dumps({"table": f"{SCHEMA}.t", "user_min": user_min, "item_min": item_min})
    subprocess.run(
        [shutil.which("dbt"), "run-operation", "kcore_prune_table", "--args", args, "--profiles-dir", "."],
        cwd=DBT_DIR, check=True, capture_output=True,
    )
    with psycopg.connect(DSN) as conn:
        result = set(conn.execute(f"SELECT user_id, parent_asin FROM {SCHEMA}.t").fetchall())
        conn.execute(f"DROP SCHEMA {SCHEMA} CASCADE")
        conn.commit()
    return result


@pytest.mark.skipif(shutil.which("dbt") is None, reason="dbt not installed")
def test_needs_more_than_one_pass():
    # Pass 1 drops p3 and u4 (one row each). That leaves u2 and p2 with one
    # row each, so pass 2 drops them. A single pass would keep (u2, p2).
    rows = [("u1", "p1"), ("u1", "p4"), ("u3", "p1"), ("u3", "p4"),
            ("u2", "p2"), ("u2", "p3"), ("u4", "p2")]
    assert prune(rows, 2, 2) == {("u1", "p1"), ("u1", "p4"), ("u3", "p1"), ("u3", "p4")}


@pytest.mark.skipif(shutil.which("dbt") is None, reason="dbt not installed")
def test_everything_removed():
    assert prune([("u1", "p1"), ("u1", "p2"), ("u2", "p1")], 3, 3) == set()


@pytest.mark.skipif(shutil.which("dbt") is None, reason="dbt not installed")
def test_already_a_kcore_is_unchanged():
    rows = [("u1", "p1"), ("u1", "p2"), ("u2", "p1"), ("u2", "p2")]
    assert prune(rows, 2, 2) == set(rows)
