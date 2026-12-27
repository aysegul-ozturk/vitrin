import os

import numpy as np
import psycopg
import pytest

from embed.load import load_vectors
from search.benchmark import ann_top, exact_top, recall
from search.timing import collect, stage

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")


def test_stage_timings_only_inside_collect():
    with stage("outside"):
        pass  # no error, nothing recorded
    with collect() as t:
        with stage("a"):
            pass
        with stage("a"):
            pass
    assert set(t) == {"a"} and t["a"] >= 0


@pytest.fixture
def conn():
    with psycopg.connect(DSN, autocommit=True) as c:
        yield c
        c.execute("drop schema if exists bench_test cascade")


def test_ann_recall_against_exact(conn):
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(300, 16)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = [f"p{n}" for n in range(300)]
    load_vectors(conn, "t", ids, vecs, schema="bench_test")
    queries = list(range(20))
    exact = exact_top(vecs, queries, 10)
    assert all(q not in e for q, e in zip(queries, exact))  # the query item is excluded
    approx, times = ann_top(conn, "t", ids, vecs, queries, 10, ef=200, schema="bench_test")
    assert recall(exact, approx, 10) > 0.95 and len(times) == 20
    assert recall(exact, exact, 10) == 1.0
