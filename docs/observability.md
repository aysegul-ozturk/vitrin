# Observability, load and latency budget (step 9)

## What is measured

**API** (`GET /metrics`, `api/metrics.py`):

| Metric | Labels | Meaning |
|---|---|---|
| `vitrin_http_requests_total` | route, method, status | traffic and errors; route is the template, never the raw URL |
| `vitrin_http_request_duration_seconds` | route | latency histogram, buckets dense around the 150 ms budget |
| `vitrin_stage_duration_seconds` | endpoint, stage | where a request spends its time: recommend = profile, candidates, features, rank, explain; search = encode, ann, rescore, bm25 |
| `vitrin_events_total` | outcome | stored, duplicate, rejected |
| `vitrin_results_returned` | endpoint | empty result lists show up here |
| `vitrin_ready`, `vitrin_catalog_size` | | readiness, catalog size |

Every `/search` and `/recommend` response also carries `timings_ms` with
the same stages, for debugging a single request.

**Worker** (`:9101/metrics`): `vitrin_jobs_total{outcome}` (done, retried,
failed, recovered), `vitrin_jobs_pending`, and
`vitrin_jobs_oldest_pending_seconds`, the queue lag: how far
recommendations trail the newest events.

**Readiness**: the API accepts connections only after the encoders,
indexes and ranker are loaded and warmed. The Docker healthcheck calls
`/health`; `make api` uses `docker compose up --wait` and returns only
when the API is healthy, which fixes the "empty reply" seen in step 7
when requests arrived during start-up.

## Dashboard

`make api` also starts Prometheus (localhost:9090) and Grafana
(localhost:3000, no login). The provisioned "Vitrin" dashboard shows p95
for /recommend and /search against the 150 ms budget, the error rate, the
queue lag, requests per second, p50/p95/p99 by route, p95 per stage for
both endpoints, responses by status, events by outcome and worker
throughput. Prometheus also scrapes an API started on the Mac with `make
api-local`.

## Tools

```bash
make load-test                   # Locust, 20 users, 2 minutes -> results/load_report.md
make load-test USERS=100 DURATION=1m
make benchmark-ann               # HNSW ef_search vs recall and latency
make benchmark-search            # p50/p95 and per-stage time for every search system
VITRIN_FUSION_DEPTH=50 make eval-search   # quality at a cheaper fusion setting
```

The Locust mix per simulated shopper: 50% recommendations, 30% search
with the default system, 10% keyword search, 10% purchase events, with
real user ids, products and the labelled queries.

## Changes made for latency

- Item feature arrays are cached per snapshot (step 7): a recommendation
  went from ~0.7 s to ~40 ms.
- Vector search used one shared database connection, so concurrent
  searches queued behind each other; it now takes a connection per query
  from a pool, and `ef_search` is set transaction-locally so a pooled
  connection never carries another request's setting.
- Fusion and hybrid candidate depths are configurable
  (`VITRIN_FUSION_DEPTH`, `VITRIN_HYBRID_DEPTH`) to measure the
  quality-latency trade-off.

## First measurements (synthetic 4.6M-interaction database, 2-core VM, BM25 as search)

Locust and the API shared the two cores, so these numbers are pessimistic.

| Load | /recommend p50 / p95 | /search (bm25) p95 | /events p95 | Within budget |
|---|---|---|---|---|
| 20 users, 15 req/s | 38 / 69 ms | 6 ms | 10 ms | yes |
| 100 users, 74 req/s | 81 / 300 ms | 60 ms | 94 ms | no |

A single API process saturates around 40 recommendations per second on
two cores; beyond that requests queue. The real-data numbers on the Mac
and in Docker go below.

## Latency budget on the real data

To be filled from `make benchmark-search`, `make benchmark-ann` and
`make load-test` on the Video_Games data.
