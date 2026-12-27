"""API integration test: real HTTP layer, real Postgres for events, the real
recommendation service on a tiny catalog, a stub search system."""
import os
from datetime import datetime, timedelta

import lightgbm as lgb
import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

from api.events import EventStore
from pipeline.simulator import Faults, check_outcomes, plan, send, verify_profiles
from pipeline.worker import Worker
from api.main import create_app
from api.services import Services
from recommenders.features import FEATURES
from recommenders.interactions import Interactions
from recommenders.item_vectors import ItemVectors, normalise
from recommenders.serving import RecommendService

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
T0 = datetime(2022, 1, 1)
ITEMS = [f"i{n}" for n in range(12)]
ROWS = [(f"u{u}", ITEMS[(u * 3 + j) % len(ITEMS)], T0 + timedelta(days=u * 5 + j)) for u in range(10) for j in range(3)]


class StubSearch:
    def search(self, query, k=10):
        return [(ITEMS[n], 1.0 - n / 10, ITEMS[n]) for n in range(k)]


def tiny_booster():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, len(FEATURES)))
    y = (X[:, 0] > 0).astype(int)
    data = lgb.Dataset(X, y, group=[20] * 10, feature_name=FEATURES)
    return lgb.train({"objective": "lambdarank", "verbose": -1, "min_data_in_leaf": 5}, data, num_boost_round=5)


@pytest.fixture
def client():
    rng = np.random.default_rng(1)
    text = normalise(rng.normal(size=(len(ITEMS), 8)).astype(np.float32))
    image = normalise(rng.normal(size=(len(ITEMS), 4)).astype(np.float32))
    vecs = ItemVectors(ITEMS, text, image, np.ones(len(ITEMS), bool), np.ones(len(ITEMS), bool))
    meta = {i: {"category_l2": "Switch", "price": 20.0, "has_description": True} for i in ITEMS}
    recommender = RecommendService(Interactions.from_rows(ROWS), ITEMS, vecs, vecs.fused(0.5), meta,
                                   tiny_booster(), titles={i: f"Title {i}" for i in ITEMS})
    events = EventStore(DSN, schema="app_test")
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("truncate app_test.events, app_test.jobs, app_test.user_profiles")
    products = {i: {"title": f"Title {i}", "image_url": None, "price": 20.0} for i in ITEMS}
    services = Services({"stub": StubSearch()}, "stub", products, recommender, events)
    with TestClient(create_app(build=lambda: services)) as c:
        yield c
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("drop schema if exists app_test cascade")


def test_health_and_search(client):
    assert client.get("/health").json()["catalog_size"] == len(ITEMS)
    body = client.get("/search", params={"q": "zelda", "k": 3}).json()
    assert body["system"] == "stub" and [r["parent_asin"] for r in body["results"]] == ITEMS[:3]
    assert client.get("/search", params={"q": "zelda", "system": "nope"}).status_code == 400
    assert client.get("/search", params={"q": ""}).status_code == 422


def test_recommend_known_user_excludes_history_and_explains(client):
    body = client.get("/recommend", params={"user_id": "u1", "k": 5}).json()
    assert body["known_user"] is True and len(body["results"]) == 5
    history = {i for u, i, _ in ROWS if u == "u1"}
    assert not {r["parent_asin"] for r in body["results"]} & history
    assert all("reasons" in r for r in body["results"])
    assert all(reason["feature"] in FEATURES for r in body["results"] for reason in r["reasons"])


def test_cold_user_gets_recommendations(client):
    body = client.get("/recommend", params={"user_id": "nobody", "k": 4}).json()
    assert body["known_user"] is False and len(body["results"]) == 4


def worker_for(client, **kwargs):
    store = client.app.state.services.events
    return Worker(store.pool, schema=store.schema, backoff_base=0.01, **kwargs)


def test_events_are_idempotent_and_reach_recommendations_through_the_worker(client):
    event = {"event_id": "e1", "user_id": "newbie", "parent_asin": "i3", "occurred_at": "2023-01-05T10:00:00"}
    first = client.post("/events", json=event)
    assert first.status_code == 202 and first.json()["duplicate"] is False
    assert client.post("/events", json=event).json()["duplicate"] is True
    before = client.get("/recommend", params={"user_id": "newbie", "k": 5}).json()
    assert before["known_user"] is False and before["pending_events"] == 1  # stored, not processed yet
    assert worker_for(client).drain()
    after = client.get("/recommend", params={"user_id": "newbie", "k": 5}).json()
    assert after["known_user"] is True and after["profile_events"] == 1 and after["pending_events"] == 0
    assert "i3" not in {r["parent_asin"] for r in after["results"]}


def test_bad_events_are_rejected(client):
    good = {"event_id": "e2", "user_id": "u1", "parent_asin": "i0", "occurred_at": "2023-01-05T10:00:00"}
    assert client.post("/events", json={**good, "parent_asin": "B000UNKNOWN"}).status_code == 422
    assert client.post("/events", json={**good, "occurred_at": "not a date"}).status_code == 422
    assert client.post("/events", json={k: v for k, v in good.items() if k != "user_id"}).status_code == 422
    assert client.post("/events", json={**good, "event_type": "click"}).status_code == 422


def test_item_features_do_not_depend_on_request_order(client):
    """An overlay user's later cutoff must not leak into the shared item cache."""
    from recommenders.features import _item_arrays, snapshot_item_arrays

    late = {"event_id": "e9", "user_id": "late", "parent_asin": "i2", "occurred_at": "2030-01-01T00:00:00"}
    client.post("/events", json=late)
    worker_for(client).drain()
    client.get("/recommend", params={"user_id": "late", "k": 3})  # first request fills the cache
    service = client.app.state.services.recommender
    cached = snapshot_item_arrays(service.snapshot, service.catalog)
    fresh = _item_arrays(service.snapshot, service.catalog)
    for a, b in zip(cached, fresh):
        np.testing.assert_array_equal(a, b)


def test_replay_with_faults_equals_batch(client):
    """Simulator end to end: duplicates, late and malformed events, and a worker
    that fails 30% of jobs on purpose; profiles must equal a one-pass build."""
    start = datetime(2023, 2, 1)
    rows = [(f"r{n % 15}", ITEMS[(n * 7) % len(ITEMS)], start + timedelta(hours=n)) for n in range(300)]
    faults = Faults(duplicate=0.1, late=0.1, late_shift=40, malformed=0.1, seed=3)
    planned = plan(rows, faults)
    labels = {label.split(":")[0] for label, _ in planned}
    assert {"valid", "duplicate", "late", "malformed"} <= labels
    outcomes = send(planned, client)
    for name, ok, detail in check_outcomes(outcomes, planned):
        assert ok, f"{name}: {detail}"
    worker = worker_for(client, fail_rate=0.3, max_attempts=20, seed=1)
    assert worker.drain(timeout=60)
    assert worker.stats["retried"] > 0
    with psycopg.connect(DSN) as conn:
        users, mismatched = verify_profiles(conn, "app_test", rows)
    assert users == 15 and not mismatched


def test_rerunning_a_replay_is_safe(client):
    """Events stored by an earlier run come back as duplicates, and the checks
    account for them."""
    start = datetime(2023, 3, 1)
    rows = [(f"q{n % 5}", ITEMS[n % len(ITEMS)], start + timedelta(hours=n)) for n in range(60)]
    planned = plan(rows, Faults(duplicate=0.1, late=0.1, late_shift=10, malformed=0.1, seed=5))
    first = send(planned[:30], client)
    assert all(ok for _, ok, _ in check_outcomes(first, planned[:30]))
    from pipeline.simulator import count_already_stored

    with psycopg.connect(DSN) as conn:
        already = count_already_stored(conn, "app_test", planned)
    assert already > 0
    second = send(planned, client)
    for name, ok, detail in check_outcomes(second, planned, already):
        assert ok, f"{name}: {detail}"


def test_metrics_and_timings(client):
    body = client.get("/recommend", params={"user_id": "u1", "k": 3}).json()
    assert {"candidates", "features", "rank"} <= set(body["timings_ms"])
    assert "timings_ms" in client.get("/search", params={"q": "zelda"}).json()
    client.post("/events", json={"event_id": "m1", "user_id": "u1", "parent_asin": "nope",
                                 "occurred_at": "2023-01-01T00:00:00"})
    client.post("/events", json={"event_id": "m2", "user_id": "u1"})  # schema error
    text = client.get("/metrics").text
    assert 'vitrin_http_requests_total{method="GET",route="/recommend",status="200"}' in text
    assert 'vitrin_stage_duration_seconds_count{endpoint="recommend",stage="features"}' in text
    assert 'vitrin_events_total{outcome="rejected"}' in text
    assert "vitrin_ready 1.0" in text
    assert 'route="/metrics"' not in text  # scrapes are not counted as traffic


def test_example_users_and_history(client):
    users = client.get("/users/examples", params={"n": 3}).json()["users"]
    assert len(users) == 3 and all(u["history_size"] == 3 for u in users)
    body = client.get("/users/u1/history").json()
    base = [i for u, i, _ in ROWS if u == "u1"]
    assert [r["parent_asin"] for r in body["results"]] == base[::-1]  # most recent first
    assert all(r["source"] == "history" and r["title"] for r in body["results"])
    client.post("/events", json={"event_id": "h1", "user_id": "u1", "parent_asin": "i11",
                                 "occurred_at": "2023-01-05T10:00:00"})
    assert worker_for(client).drain()
    body = client.get("/users/u1/history").json()
    assert body["results"][0] == {**body["results"][0], "parent_asin": "i11", "source": "event"}
    assert client.get("/users/nobody/history").json()["results"] == []
