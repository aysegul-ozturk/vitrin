"""Vitrin API.

    uvicorn api.main:app --port 8000          # or: make api-local / make api

GET  /health        200 once models are loaded (readiness)
GET  /metrics       Prometheus metrics
GET  /search?q=zelda+switch&k=10&system=hybrid
GET  /recommend?user_id=...&k=10&explain=true
POST /events   {"event_id", "user_id", "parent_asin", "event_type", "occurred_at"}
"""
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError

from api import metrics
from api.events import Event
from search.timing import collect, stage


def _ms(timings):
    return {name: round(1000 * seconds, 1) for name, seconds in timings.items()}


def create_app(build=None):
    @asynccontextmanager
    async def lifespan(app):
        if build is None:
            from api.services import build_services

            app.state.services = build_services()
        else:
            app.state.services = build()
        metrics.CATALOG.set(len(app.state.services.recommender.catalog.ids))
        metrics.READY.set(1)
        yield
        metrics.READY.set(0)
        app.state.services.events.close()

    app = FastAPI(title="Vitrin", lifespan=lifespan)
    app.add_middleware(metrics.MetricsMiddleware)

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics():
        return metrics.metrics_response()

    def services():
        return app.state.services

    @app.get("/health")
    def health():
        s = services()
        return {"status": "ok", "search_systems": list(s.search_systems), "default_search": s.default_search,
                "catalog_size": len(s.recommender.catalog.ids), "snapshot_cutoff": s.recommender.cutoff.isoformat()}

    @app.get("/search")
    def search(q: str = Query(min_length=1, max_length=200), k: int = Query(10, ge=1, le=100),
               system: str | None = None):
        s = services()
        if system is not None and system not in s.search_systems:
            raise HTTPException(400, f"unknown system {system!r}; available: {sorted(s.search_systems)}")
        start = time.perf_counter()
        with collect() as timings:
            name, results = s.search(q, k, system)
        metrics.observe_stages("search", timings)
        metrics.RESULTS.labels("search").observe(len(results))
        return {"query": q, "system": name, "took_ms": round(1000 * (time.perf_counter() - start), 1),
                "timings_ms": _ms(timings), "results": results}

    @app.get("/recommend")
    def recommend(user_id: str = Query(min_length=1, max_length=128), k: int = Query(10, ge=1, le=100),
                  explain: bool = True):
        s = services()
        start = time.perf_counter()
        with collect() as timings:
            # New events reach recommendations through the profile the worker
            # maintains; events not yet processed are reported as pending.
            with stage("profile"):
                profile = s.events.profile(user_id)
                pending = s.events.event_count(user_id) - (profile[1] if profile else 0)
            events = [(item, profile[2]) for item in profile[0]] if profile else []
            known, items = s.recommender.recommend(user_id, events=events, k=k, explain=explain)
        metrics.observe_stages("recommend", timings)
        metrics.RESULTS.labels("recommend").observe(len(items))
        results = []
        for item in items:
            out = s.product(item["parent_asin"], item["score"])
            if "reasons" in item:
                out["reasons"] = item["reasons"]
            results.append(out)
        return {"user_id": user_id, "known_user": known, "profile_events": profile[1] if profile else 0,
                "pending_events": pending,
                "took_ms": round(1000 * (time.perf_counter() - start), 1), "timings_ms": _ms(timings),
                "results": results}

    @app.get("/users/examples")
    def example_users(n: int = Query(8, ge=1, le=50), min_history: int = Query(3, ge=1),
                      max_history: int = Query(20, ge=1)):
        """Known users with a readable history, for the demo. Deterministic."""
        history = services().recommender.snapshot.history
        users = sorted(u for u, items in history.items() if min_history <= len(items) <= max_history)
        step = max(1, len(users) // n)
        return {"users": [{"user_id": u, "history_size": len(history[u])} for u in users[::step][:n]]}

    @app.get("/users/{user_id}/history")
    def user_history(user_id: str = Path(min_length=1, max_length=128), k: int = Query(10, ge=1, le=100)):
        """Most recent first: processed live events, then the base snapshot."""
        s = services()
        profile = s.events.profile(user_id)
        live = list(reversed(profile[0])) if profile else []
        base = list(reversed(s.recommender.snapshot.history.get(user_id, [])))
        items = [(a, "event") for a in live] + [(a, "history") for a in base if a not in set(live)]
        return {"user_id": user_id, "results": [dict(s.product(a, 0.0), source=src) for a, src in items[:k]]}

    @app.post("/events", status_code=202)
    def add_event(event: Event):
        s = services()
        if event.parent_asin not in s.recommender.catalog.index:
            metrics.EVENTS.labels("rejected").inc()
            raise HTTPException(422, f"unknown product {event.parent_asin!r}")
        stored = s.events.add(event)
        metrics.EVENTS.labels("stored" if stored else "duplicate").inc()
        return {"accepted": True, "duplicate": not stored, "event_id": event.event_id}

    @app.exception_handler(RequestValidationError)
    async def count_rejected(request, exc):
        if request.url.path == "/events":
            metrics.EVENTS.labels("rejected").inc()
        return await request_validation_exception_handler(request, exc)

    return app


app = create_app()
