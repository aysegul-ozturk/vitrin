"""Vitrin API.

    uvicorn api.main:app --port 8000          # or: make api-local / make api

GET  /health
GET  /search?q=zelda+switch&k=10&system=hybrid
GET  /recommend?user_id=...&k=10&explain=true
POST /events   {"event_id", "user_id", "parent_asin", "event_type", "occurred_at"}
"""
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from api.events import Event


def create_app(build=None):
    @asynccontextmanager
    async def lifespan(app):
        if build is None:
            from api.services import build_services

            app.state.services = build_services()
        else:
            app.state.services = build()
        yield
        app.state.services.events.close()

    app = FastAPI(title="Vitrin", lifespan=lifespan)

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
        name, results = s.search(q, k, system)
        return {"query": q, "system": name, "took_ms": round(1000 * (time.perf_counter() - start), 1),
                "results": results}

    @app.get("/recommend")
    def recommend(user_id: str = Query(min_length=1, max_length=128), k: int = Query(10, ge=1, le=100),
                  explain: bool = True):
        s = services()
        start = time.perf_counter()
        # New events reach recommendations through the profile the worker
        # maintains; events not yet processed are reported as pending.
        profile = s.events.profile(user_id)
        events = [(item, profile[2]) for item in profile[0]] if profile else []
        pending = s.events.event_count(user_id) - (profile[1] if profile else 0)
        known, items = s.recommender.recommend(user_id, events=events, k=k, explain=explain)
        results = []
        for item in items:
            out = s.product(item["parent_asin"], item["score"])
            if "reasons" in item:
                out["reasons"] = item["reasons"]
            results.append(out)
        return {"user_id": user_id, "known_user": known, "profile_events": profile[1] if profile else 0,
                "pending_events": pending,
                "took_ms": round(1000 * (time.perf_counter() - start), 1), "results": results}

    @app.post("/events", status_code=202)
    def add_event(event: Event):
        s = services()
        if event.parent_asin not in s.recommender.catalog.index:
            raise HTTPException(422, f"unknown product {event.parent_asin!r}")
        stored = s.events.add(event)
        return {"accepted": True, "duplicate": not stored, "event_id": event.event_id}

    return app


app = create_app()
