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

## Latency budget on the real data (Video_Games, API in Docker on an M1 Pro, CPU only)

Locust, 20 shoppers for 2 minutes (~15 requests/s in total).

**Default search `fusion_full_image`:**

| endpoint | p50 | p95 | p99 | within 150 ms |
|---|---|---|---|---|
| /recommend | 51 ms | 160 ms | 480 ms | no |
| /search (fusion) | 320 ms | 970 ms | 1,700 ms | no |
| /search?system=bm25 | 8 ms | 54 ms | 150 ms | yes |
| /events | 9 ms | 45 ms | 270 ms | yes (50 ms) |

Where /search spent its time (single requests without load: encode
110-240 ms, ann 86-250 ms, rescore 12-35 ms; p95 under load: encode
~500 ms, ann ~480 ms): two encoders on the CPU (bge and CLIP's text
tower) and two HNSW queries with 200 candidates each (ef_search 400), all
competing for the same cores. For /recommend, candidate generation
dominated (p95 ~109 ms).

**Default search `dense_full`** (same traffic, `VITRIN_LOAD_SEARCH_SYSTEM=dense_full`):

| endpoint | p50 | p95 | p99 | within 150 ms |
|---|---|---|---|---|
| /recommend | 36 ms | 74 ms | 120 ms | yes |
| /search (dense_full) | 72 ms | 150 ms | 210 ms | yes, without headroom |
| /search?system=bm25 | 7 ms | 21 ms | 38 ms | yes |
| /events | 8 ms | 25 ms | 35 ms | yes |

**Decision: the default search system is `dense_full`.** It drops the
CLIP encoder, the second HNSW query and the rescoring step; search p95
fell from 970 to 150 ms. In step 5 the image side added +0.031 NDCG@10
over `dense_full` (0.886 vs 0.855), not significant (p = 0.29). The fusion
systems stay available with `system=`.

/recommend p95 also fell, from 160 to 74 ms, without any change to its
code: search and recommendations share the API process and its cores,
and CLIP no longer takes them. The interaction is only visible under
load.

Open: /search p95 sits exactly at the budget; `make benchmark-ann` shows
how much ef_search can be lowered for the remaining HNSW query.
