"""Worker and profile guarantees under failure, against a real Postgres."""
import os
import threading
from collections import Counter
from datetime import datetime, timedelta

import psycopg
import pytest
from psycopg_pool import ConnectionPool

from api.events import Event
from pipeline.profiles import rebuild_profile
from pipeline.store import EventStore
from pipeline.worker import Worker

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
SCHEMA = "pipe_test"
T0 = datetime(2023, 1, 1)


@pytest.fixture
def store():
    pool = ConnectionPool(DSN, min_size=1, max_size=8, open=True)
    with pool.connection() as conn:
        conn.execute(f"drop schema if exists {SCHEMA} cascade")
    s = EventStore(DSN, schema=SCHEMA, pool=pool)
    yield s
    with pool.connection() as conn:
        conn.execute(f"drop schema if exists {SCHEMA} cascade")
    pool.close()


def ev(n, user="u", item=None, hours=None):
    return Event(event_id=f"e{n}", user_id=user, parent_asin=item or f"i{n}",
                 occurred_at=T0 + timedelta(hours=n if hours is None else hours))


def count(store, sql):
    with store.pool.connection() as conn:
        return conn.execute(sql.format(s=SCHEMA)).fetchone()[0]


def test_duplicate_event_creates_one_row_and_one_job(store):
    assert store.add(ev(1)) is True
    assert store.add(ev(1)) is False
    assert count(store, "select count(*) from {s}.events") == 1
    assert count(store, "select count(*) from {s}.jobs") == 1


def test_profile_rebuild_is_idempotent(store):
    store.add(ev(1))
    store.add(ev(2))
    with store.pool.connection() as conn:
        assert rebuild_profile(conn, SCHEMA, "u") is True
        assert rebuild_profile(conn, SCHEMA, "u") is False  # same events, nothing changes
    assert count(store, "select version from {s}.user_profiles") == 1


def test_late_event_lands_in_time_order(store):
    for n in (1, 3, 4):
        store.add(ev(n))
    Worker(store.pool, SCHEMA, backoff_base=0.01).drain()
    store.add(ev(2))  # arrives after newer events
    Worker(store.pool, SCHEMA, backoff_base=0.01).drain()
    assert store.profile("u")[0] == ["i1", "i2", "i3", "i4"]
    assert store.profile("u")[1] == 4


def test_transient_failures_are_retried(store):
    calls = Counter()

    def flaky(conn, schema, payload):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("database hiccup")
        rebuild_profile(conn, schema, payload["user_id"])

    store.add(ev(1))
    worker = Worker(store.pool, SCHEMA, handlers={"update_profile": flaky}, backoff_base=0.01)
    assert worker.drain()
    assert calls["n"] == 3 and worker.stats == {"done": 1, "retried": 2, "failed": 0, "recovered": 0}
    assert count(store, "select attempts from {s}.jobs") == 3
    assert store.profile("u")[0] == ["i1"]


def test_permanent_failure_is_recorded_not_lost(store):
    def broken(conn, schema, payload):
        raise ValueError("bad payload")

    store.add(ev(1))
    worker = Worker(store.pool, SCHEMA, handlers={"update_profile": broken}, max_attempts=3, backoff_base=0.01)
    assert worker.drain()
    with store.pool.connection() as conn:
        status, attempts, error = conn.execute(f"select status, attempts, last_error from {SCHEMA}.jobs").fetchone()
    assert (status, attempts) == ("failed", 3) and "bad payload" in error


def test_job_of_a_crashed_worker_is_recovered(store):
    store.add(ev(1))
    with store.pool.connection() as conn:  # a worker claimed it an hour ago and died
        conn.execute(f"update {SCHEMA}.jobs set status = 'running', attempts = 1, "
                     "locked_at = now() - interval '1 hour'")
    worker = Worker(store.pool, SCHEMA, visibility_timeout=60, backoff_base=0.01)
    assert worker.drain()
    assert worker.stats["recovered"] == 1 and worker.stats["done"] == 1
    assert store.profile("u")[0] == ["i1"]


def test_concurrent_workers_process_each_job_once(store):
    for n in range(200):
        store.add(ev(n, user=f"u{n % 20}"))
    handled = Counter()

    def run(name):
        w = Worker(store.pool, SCHEMA, batch=5, backoff_base=0.01)
        handled[name] = w.run_once()

    threads = [threading.Thread(target=run, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(handled.values()) == 200          # every job handled exactly once in total
    assert count(store, "select count(*) from {s}.jobs where status = 'done'") == 200
    assert count(store, "select max(attempts) from {s}.jobs") == 1
    assert count(store, "select count(*) from {s}.user_profiles") == 20
    assert count(store, "select sum(n_events) from {s}.user_profiles") == 200
