# Vitrin: system design

This document describes the system as built (step 12). It replaces the
step 1 draft (`docs/design.md`) as the main reference. Numbers come from
the measurements in the other documents; each section links to its source.

## 1. Problem and scope

Product search and product recommendations both pick about ten items for a
person out of a large catalog. Vitrin serves both from one backbone:
candidate generation, ranking, and an offline evaluation that every change
goes through.

- **Data:** Amazon Reviews 2023, `Video_Games` category: 4.6M reviews,
  137k products with titles, descriptions and photos
  ([decision 0001](decisions/0001-dataset-video-games.md)). There are no
  real search queries or real users. Search is evaluated on 200
  hand-written, labelled queries, and recommendations on future purchases
  (time split).
- **Goals:** search and recommendations over one catalog, measured
  against baselines; p95 latency under 150 ms; correct handling of
  duplicate, late and malformed events; one command to run everything.
- **Non-goals:** Kubernetes, microservices, Kafka, real personal data,
  an always-on public deployment
  ([decision 0003](decisions/0003-no-always-on-server.md)).

## 2. Architecture

```mermaid
flowchart LR
    subgraph offline["Offline (batch)"]
        A[Amazon Reviews 2023<br/>jsonl.gz] -->|ingest, idempotent| B[(raw)]
        B -->|dbt| C[(staging)] -->|dbt| D[(intermediate<br/>k-core)] -->|dbt| E[(marts<br/>interactions, products)]
        E --> F[BM25 index<br/>bm25s]
        E --> G[Encoders<br/>bge-small, CLIP ViT-B-32]
        G --> H[(features<br/>pgvector HNSW)]
        E --> I[Ranker training<br/>LightGBM lambdarank]
        I --> J[MLflow registry<br/>@champion]
    end

    subgraph online["Online (Docker Compose)"]
        K[FastAPI] -->|search| F
        K -->|ANN| H
        J -->|export| K
        K -->|event + job,<br/>one transaction| L[(app.events<br/>app.jobs)]
        M[Worker<br/>SKIP LOCKED] --> L
        M --> N[(app.user_profiles)]
        N -->|recommend| K
        O[Streamlit demo] --> K
    end

    subgraph obs["Monitoring"]
        P[Prometheus] --> Q[Grafana]
    end
    K -. /metrics .-> P
    M -. :9101 .-> P
```

Everything runs on one Postgres 16 with pgvector: raw data, dbt layers,
vectors and the event tables. One API process holds the query encoders,
the BM25 index, the item feature cache and the ranker. One worker process
turns events into user profiles.

## 3. Request paths

Latency figures come from Locust with 20 shoppers (~15 requests/s) against
the API in Docker on an M1 Pro, CPU only, `VITRIN_TORCH_THREADS=1`
([observability](observability.md)).

### Search: `GET /search?q=` (default system `dense_full`)

| stage | what happens | time |
|---|---|---|
| encode | bge-small encodes the query (384 dims) | about two thirds of the request |
| ann | HNSW query on `features.text_full`, ef_search 100 | 3-7 ms at k = 10 |
| total | | p50 48 ms, **p95 110 ms** |

Other systems are available with `system=`: `bm25` (p95 ~20 ms),
`hybrid` (BM25 + dense, RRF), `fusion_full_image` (text + CLIP image
vectors, rescored). Fusion had the best NDCG@10 but cost a second encoder
and a second deep HNSW query: p95 970 ms under the same load. That is why
it is not the default (section 6).

### Recommendations: `GET /recommend?user_id=`

| stage | what happens |
|---|---|
| profile | base history from the snapshot plus the user's live profile from `app.user_profiles` |
| candidates | union of item-item co-occurrence (100), content vectors of the last 5 items (100), 90-day popularity (50) |
| features | 21 features from cached item arrays and the user's history (`recommenders/features.py`, the same code as training) |
| rank | LambdaMART scores the candidates |
| explain | TreeSHAP contributions, top three features per item |
| total | p50 35 ms, **p95 ~70 ms**; candidate generation is the largest stage |

The response includes `pending_events`, the number of the user's events
the worker has not processed yet, so a client can see that the list is
eventually consistent.

### Events: `POST /events`

Validation, then one transaction: insert into `app.events` (primary key
`event_id`) and insert an `update_profile` job. **p95 22 ms.** A repeated
`event_id` returns `duplicate: true` and writes nothing.

### Offline paths

| path | command | output |
|---|---|---|
| batch build | `make load dbt index vectors` | raw → marts, BM25 index, vectors with HNSW indexes |
| training | `make serving-model` | ranker trained before the cutoff, evaluated on the next 90 days, registered; promoted to `@champion` only if not worse on the same window ([mlops](mlops.md)) |
| evaluation | `make recommend`, `make eval-search` | metrics, paired randomization tests, logged to MLflow ([evaluation](evaluation.md), [recommendation](recommendation.md)) |
| replay | `make simulate` | real post-cutoff interactions sent as events, with injected faults ([events](events.md)) |

## 4. Data model

| schema | tables | key | rebuilt when |
|---|---|---|---|
| `raw` | `products`, `reviews`, `load_meta` | `parent_asin`; `(user_id, parent_asin, ts_ms)` | on load; reloading the same file changes nothing |
| `staging` | `stg_products`, `stg_reviews` | same | `make dbt` |
| `intermediate` | `int_first_interactions`, `int_interactions_kcore` | `(user_id, parent_asin)` | `make dbt` |
| `marts` | `fct_interactions`, `dim_products`, `item_popularity_train`, `mart_data_quality` | as above | `make dbt` |
| `features` | `text_title`, `text_full`, `image_clip` | `parent_asin`, `vector(384/384/512)`, HNSW | `make vectors`, when an encoder changes |
| `app` | `events`, `jobs`, `user_profiles` | `event_id`; `(kind, dedupe_key)`; `user_id` | live, written by the API and the worker |

- **Time split** (dbt vars): train before 2022-10-01, validation 2022 Q4,
  test from 2023-01-01. Recommendations are always scored on interactions
  after the data the model saw.
- **Point in time:** every feature is computed from interactions strictly
  before a cutoff. `tests/test_point_in_time.py` adds future interactions
  and checks that nothing changes. Amazon's `rating_number` and
  `average_rating` are excluded because they are a 2023 crawl and would
  leak future popularity.
- **What changes online:** only user profiles. Item statistics (popularity,
  co-occurrence, item age) stay as of the snapshot until the next
  `make serving-model`.

## 5. Consistency and failure handling

| concern | mechanism | tested by |
|---|---|---|
| Event and job must not diverge | transactional outbox: both rows in one transaction | `test_duplicate_event_creates_one_row_and_one_job` |
| Duplicate delivery | `event_id` primary key; `unique (kind, dedupe_key)` on jobs | duplicate tests, simulator check |
| Late events | profiles are rebuilt from stored events in `occurred_at` order | `test_late_event_lands_in_time_order` |
| Malformed events | rejected with 422, never stored | `test_bad_events_are_rejected`; 478 of 478 rejected in the full replay |
| At-least-once jobs | rebuild is idempotent; version changes only when content does | `test_profile_rebuild_is_idempotent` |
| Failing handler | exponential backoff, `failed` after max attempts with the error kept; `make requeue-failed` | retry and permanent-failure tests |
| Worker crash | a `running` job returns to the queue after a visibility timeout | `test_job_of_a_crashed_worker_is_recovered`; `kill -9` mid-run |
| Several workers | `FOR UPDATE SKIP LOCKED` claims, per-user advisory lock | `test_concurrent_workers_process_each_job_once` |
| Training-serving skew | one feature code path; the API refuses a model whose feature list differs | startup check |
| Serving before ready | encoders, indexes and ranker are loaded and warmed before `/health` passes; `docker compose up --wait` | step 9 |
| Bad model release | promotion gate on the same evaluation window, tolerance 0.0005; `make rollback V=` | `tests/test_tracking.py` |

End to end: the full replay of 21,847 real interactions (23,391 deliveries
with repeats, late and malformed events) ran at ~390 events/s, no job
failed, and all 12,746 worker-built profiles equalled a one-pass batch
build.

## 6. Decisions and alternatives

| decision | alternative | why this one |
|---|---|---|
| Postgres + pgvector for vectors | a vector database (Qdrant, Milvus) | 137k items × 3 vector tables fit one Postgres. HNSW gives recall@10 0.98 at 4-7 ms, and the query encoder, not the index, dominates latency. One database also means the outbox, events and vectors share transactions and backups. |
| Jobs table as the queue | Kafka, RabbitMQ | One producer and one consumer, ~400 events/s measured. The outbox is atomic for free in the same database. Kafka adds a broker and a second consistency boundary for no measured need. |
| LambdaMART (LightGBM) | neural rankers (DLRM, two-tower plus cross-encoder) | Tabular features, 1.1M training rows, trains in about a minute on a laptop, TreeSHAP gives explanations. The ceiling is candidate generation, not the ranker: only 4,766 of 28,324 training users had a label among their candidates. |
| `dense_full` as default search | `fusion_full_image` | Fusion was better by +0.031 NDCG@10 on the dev set (p = 0.29) and +0.038 on the holdout (not significant under any grade map). It costs 970 vs 150 ms search p95. |
| `VITRIN_TORCH_THREADS=1` | PyTorch default (all cores) | Concurrent short encodes that each claim every core slow each other down: search p50 -30%, p95 -20% with one thread. |
| Single VM, Docker Compose | Kubernetes | One person, one ~4 GB stack, services that do not scale independently yet. The compose file runs on any VM. |
| No always-on deployment | free hosts | None fits ~4 GB RAM plus a persistent Postgres for free; `make share` gives a link on demand ([decision 0003](decisions/0003-no-always-on-server.md)). |
| Pretrained encoders, no fine-tuning | fine-tuned bi-encoder | No real query logs to train on; the evaluation set is too small to tune on without overfitting. |

## 7. Capacity and scaling

**Measured.** At ~15 requests/s on a laptop in Docker, every endpoint is
within budget. On a 2-core VM with a synthetic 4.6M-interaction database,
one API process saturated at about 40 recommendations/s; at 74 requests/s
recommend p95 rose to 300 ms. The API holds about 3.1 GB under load,
mostly PyTorch and the encoders.

**The binding resources, in order:**

1. CPU for the query encoder (search) and candidate generation plus
   features (recommend). Both are per-request compute in one process.
2. API memory: each extra process loads the encoders again (~3 GB).
3. Postgres is far from its limits at this scale.

**At 10× traffic (~150 requests/s)** (estimates, not measured):
- Several API processes behind a load balancer. Memory forces either a
  bigger machine or a smaller encoder: an ONNX or quantised bge-small
  without PyTorch in the API image.
- A cache for repeated queries and for popular users' candidate lists.
- A read replica for vector queries if Postgres CPU becomes visible.
- More worker processes. `SKIP LOCKED` and per-user locks already allow
  this.

**At 100× traffic or a 10-100× catalog** (estimates):
- A dedicated ANN service (FAISS or a vector database), sharded, with
  vectors rebuilt offline and loaded by version.
- Precomputed candidates per user, refreshed by a stream, instead of
  per-request candidate generation.
- A message queue (Kafka) when there are several consumers of events:
  profiles, item statistics, analytics. Item statistics would move from
  snapshot-only to near-real-time.
- A feature store, so that online and offline features keep sharing one
  definition when they are no longer computed in one process.
- Online learning or frequent retraining: video game demand follows
  releases, and recency features dominate the ranker.

## 8. Known limits and open problems

- **Candidate generation caps recommendations.** The ranker's Recall@100
  (0.13) is close to what the candidates reach; better generators
  (two-tower, sequential models) are the next lever.
- **Cold users** get slightly worse results from the ranker than from
  recent popularity alone (test NDCG@10 0.0204 vs 0.0229). Routing them to
  popularity is planned, not done.
- **Seasonal shift:** the ranker's gain over recent popularity was +54% on
  validation (Q4) and +20% on test (Q1). It is trained on one 90-day
  window.
- **Search labels:** LLM-made, with roughly 0.60 quadratic kappa against
  a non-expert human on 101 pairs; the 153 holdout queries are not
  audited. Only "the image helps a title-only text" holds under every
  grade map ([evaluation](evaluation.md)).
- **Need-based queries** ("something to keep my controller charged") are
  the weakest query type for every system (NDCG@10 0.47-0.61).
- **Images add little.** For search on full text and for recommendations,
  photos do not significantly improve on text. This agrees with the IEEE
  BigData 2026 paper this project follows up on
  ([decision 0002](decisions/0002-embedding-models-and-multimodal-question.md)).
- **Latency was measured on a laptop**, not on a dedicated server, and
  p95 varies between runs (110-330 ms for search before the thread fix).
