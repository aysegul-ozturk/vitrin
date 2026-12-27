"""Load test for the API.

    make load-test                       # 20 users for 2 minutes, headless
    locust -f loadtest/locustfile.py --host http://localhost:8000   # web UI on :8089

Traffic mix per simulated shopper (waits 0.5-2 s between requests):
recommendations 50%, search with the default system 30%, keyword search
10%, purchase events 10%. Real user ids, products and the labelled search
queries are used, so caches and indexes see realistic inputs.
"""
import os
import random
import uuid
from datetime import datetime, timezone

import psycopg
from locust import HttpUser, between, events, task

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
# Search system for the 30% "search" share; empty = the API's default
SEARCH_SYSTEM = os.environ.get("VITRIN_LOAD_SEARCH_SYSTEM", "")
DATA = {}


@events.init.add_listener
def load_inputs(environment, **_):
    with psycopg.connect(DSN) as conn:
        DATA["users"] = [r[0] for r in conn.execute(
            "select user_id from marts.fct_interactions tablesample system (5) limit 5000")]
        DATA["items"] = [r[0] for r in conn.execute(
            "select distinct parent_asin from marts.fct_interactions limit 5000")]
    DATA["users"] += [f"load-new-{n}" for n in range(500)]  # users without history
    path = os.path.join(os.path.dirname(__file__), "..", "eval", "search_queries.txt")
    DATA["queries"] = [line.strip() for line in open(path) if line.strip() and not line.startswith("#")]


class Shopper(HttpUser):
    wait_time = between(0.5, 2)

    @task(5)
    def recommend(self):
        self.client.get("/recommend", params={"user_id": random.choice(DATA["users"]), "k": 10},
                        name="/recommend")

    @task(3)
    def search(self):
        params = {"q": random.choice(DATA["queries"]), "k": 10}
        if SEARCH_SYSTEM:
            params["system"] = SEARCH_SYSTEM
        self.client.get("/search", params=params, name="/search")

    @task(1)
    def keyword_search(self):
        self.client.get("/search", params={"q": random.choice(DATA["queries"]), "k": 10, "system": "bm25"},
                        name="/search?system=bm25")

    @task(1)
    def purchase(self):
        self.client.post("/events", name="/events", json={
            "event_id": f"load-{uuid.uuid4().hex}", "user_id": random.choice(DATA["users"]),
            "parent_asin": random.choice(DATA["items"]), "event_type": "purchase",
            "occurred_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        })
