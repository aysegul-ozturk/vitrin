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

**Repeated runs** (same settings, `dense_full`, warm container unless noted):

| run | /search p50 | /search p95 | /recommend p50 | /recommend p95 |
|---|---|---|---|---|
| 1 | 72 ms | 150 ms | 36 ms | 74 ms |
| 2, right after a restart | 89 ms | 330 ms | 45 ms | 190 ms |
| 3 | 74 ms | 180 ms | 40 ms | 99 ms |
| 4 | 81 ms | 270 ms | 43 ms | 130 ms |

Medians are stable and well inside the budget; p95 for search moves
between 150 and 330 ms. The first single run was the best of four and is
not representative. Reasons: a 2-minute run has ~560 searches, so p95
rests on the slowest ~28; Docker runs in a VM on the laptop and shares
cores with Locust; and concurrent PyTorch calls on the CPU each try to use
every core. Latency is reported over several runs from here on.

**Thread cap experiment.** Two runs per setting, each started right after
a restart with the expanded warm-up (30 searches, 20 recommendations):

| setting | /search p50 | /search p95 | /recommend p50 | /recommend p95 |
|---|---|---|---|---|
| PyTorch default (all cores), run 1 | 71 ms | 140 ms | 37 ms | 83 ms |
| PyTorch default (all cores), run 2 | 68 ms | 130 ms | 35 ms | 66 ms |
| `VITRIN_TORCH_THREADS=1`, run 1 | 49 ms | 110 ms | 35 ms | 70 ms |
| `VITRIN_TORCH_THREADS=1`, run 2 | 48 ms | 110 ms | 35 ms | 74 ms |

With one thread per call, search gets faster at the median (-30%) as well
as at p95 (-20%), and the two runs agree. Concurrent encoder calls that
each claim every core were slowing each other down; a short query is
too small to gain from intra-op parallelism. Recommendation does not use
PyTorch and is unchanged. The warm-up also removed the cold-start spike:
neither post-restart run shows the 1.4 s encode peak seen before.

**Decision: `VITRIN_TORCH_THREADS` defaults to 1 in docker-compose.**
Concurrency comes from serving several requests at once, not from
splitting one small query across cores.

**Final numbers for step 9** (20 users, Docker on an M1 Pro laptop):
search p95 110 ms, recommend p95 ~70 ms, events p95 22 ms, BM25 p95
~20 ms; all within budget, no failures. The absolute budget check is
repeated on a dedicated VM in step 10.

**Decision: the default search system is `dense_full`.** It drops the
CLIP encoder, the second HNSW query and the rescoring step; search p95
fell from 970 to 150 ms. In step 5 the image side added +0.031 NDCG@10
over `dense_full` (0.886 vs 0.855), not significant (p = 0.29). The fusion
systems stay available with `system=`.

/recommend p95 also fell, from 160 to 74 ms, without any change to its
code: search and recommendations share the API process and its cores,
and CLIP no longer takes them. The interaction is only visible under
load.

### Search systems on the Mac (Apple GPU), single requests (`make benchmark-search`)

| system | p50 | p95 | mean per stage |
|---|---|---|---|
| bm25 | 0.9 ms | 2.1 ms | bm25 0.9 |
| dense_full | 23.6 ms | 37.7 ms | encode 16.5, ann 9.2 |
| hybrid | 27.5 ms | 40.2 ms | encode 16.0, ann 11.0, bm25 1.6 |
| fusion_full_image | 88.7 ms | 116.5 ms | encode 38.1, ann 41.8, rescore 9.3 |

On the GPU every system fits the budget for a single request; in Docker
(CPU only) the encoders are several times slower, which is what pushed
fusion over budget under load. For `dense_full` the query encoder is
about two thirds of the time.

### HNSW ef_search vs recall (`make benchmark-ann`, 200 catalog items as queries)

| table | k | ef_search | recall@k | p50 | p95 |
|---|---|---|---|---|---|
| text_full | 10 | 10 | 0.944 | 2.9 ms | 5.0 ms |
| text_full | 10 | 40 | 0.977 | 3.8 ms | 6.5 ms |
| text_full | 10 | 80 | 0.984 | 4.4 ms | 6.8 ms |
| text_full | 10 | 160 | 0.991 | 6.4 ms | 10.2 ms |
| text_full | 100 | 100 | 0.950 | 6.1 ms | 10.8 ms |
| text_full | 100 | 400 | 0.990 | 12.7 ms | 21.9 ms |
| image_clip | 10 | 40 | 0.978 | 4.8 ms | 7.1 ms |
| image_clip | 100 | 400 | 0.993 | 14.1 ms | 23.7 ms |

**Decision: keep ef_search at 100 for top-10 queries.** Going down to 40
would save 1-3 ms and lose about 1 point of recall; the query encoder, not
the index, dominates `dense_full`. The index is not the place to optimise.

### Fusion with fewer candidates (`VITRIN_FUSION_DEPTH=50 make eval-search`)

| system | depth 200 | depth 50 |
|---|---|---|
| fusion_full_image NDCG@10 | 0.886 | 0.862 (judged@10 0.96) |
| fusion_title_image NDCG@10 | 0.849 | 0.836 (judged@10 0.97) |
| fusion_full_image vs dense_full | +0.030, p = 0.29 | +0.007, p = 0.84 |

Fusion needs its deep candidate lists to be worth anything: at depth 50
(ef_search 100 per side) it is no better than `dense_full`, and at depth
200 it costs two encoders and two deep HNSW queries. Both settings point to
the same choice. (A few depth-50 results were never judged and count as
not relevant, so its scores are slightly pessimistic.)

### Remaining levers, not applied

For search in Docker the query encoder is the cost. Options for later:
fewer torch threads per request under concurrency, a quantised or smaller
encoder, caching embeddings of repeated queries, or a GPU host. None is
needed for the current budget.
