"""Prometheus metrics for the API, served at GET /metrics.

Route labels use the route template (/recommend), never the raw URL, so
user ids and queries cannot blow up the number of time series.
"""
import time

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

# Finer resolution around the 150 ms p95 budget
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.3, 0.5, 1.0, 2.5, 5.0, 10.0)

REQUESTS = Counter("vitrin_http_requests_total", "HTTP requests", ["route", "method", "status"])
LATENCY = Histogram("vitrin_http_request_duration_seconds", "HTTP request latency", ["route"], buckets=BUCKETS)
STAGE = Histogram("vitrin_stage_duration_seconds", "Time spent per stage of a request",
                  ["endpoint", "stage"], buckets=BUCKETS)
EVENTS = Counter("vitrin_events_total", "Events received by outcome", ["outcome"])
RESULTS = Histogram("vitrin_results_returned", "Results returned per request", ["endpoint"],
                    buckets=(0, 1, 5, 10, 20, 50, 100))
READY = Gauge("vitrin_ready", "1 once models are loaded and the API serves requests")
CATALOG = Gauge("vitrin_catalog_size", "Products the recommender can return")


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            if path != "/metrics":
                REQUESTS.labels(path, request.method, str(status)).inc()
                LATENCY.labels(path).observe(time.perf_counter() - start)


def observe_stages(endpoint, timings):
    for name, seconds in timings.items():
        STAGE.labels(endpoint, name).observe(seconds)


def metrics_response():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
