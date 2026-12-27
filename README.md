# Vitrin

[![CI](https://github.com/aysegul-ozturk/vitrin/actions/workflows/ci.yml/badge.svg)](https://github.com/aysegul-ozturk/vitrin/actions/workflows/ci.yml)

Vitrin is an end-to-end product search and recommendation system on the
Amazon Reviews 2023 `Video_Games` data (4.6M reviews, 137k products). It
covers the data pipeline (dbt), text and image search (BM25, bge-small,
CLIP, pgvector), a LambdaMART recommender, a FastAPI service with an event
pipeline that tolerates faults, MLflow model promotion and monitoring.
Every model is compared with a baseline, with significance tests.

![Vitrin demo: BM25 vs dense search, recommendations with reasons, a live purchase changing the list](docs/assets/demo.gif)

The demo (`make api`, then localhost:8501): two search systems side by
side, a user's history and recommendations with the features behind
each, and a purchase sent as an event that changes the list within a
second. [MP4 version](docs/assets/demo.mp4).

## Results

**Search**: 153 held-out queries written before any system was run on
them, NDCG@10 ([evaluation](docs/evaluation.md)):

| system | NDCG@10 | Recall@50 | |
|---|---|---|---|
| BM25 | 0.675 | 0.536 | keyword baseline |
| dense_full (bge-small, title + description) | 0.771 | 0.569 | **served by default** |
| fusion_full_image (text + CLIP image) | **0.809** | 0.634 | best quality, ~6× slower p95 under load |
| hybrid (BM25 + dense, RRF) | 0.774 | **0.705** | best recall |

Dense beats BM25 (+0.096, p = 0.0002), and adding the image to a
title-only vector helps under every grade map. Labels are LLM-made and
checked against a human on 101 pairs (quadratic kappa ≈ 0.60). The
evaluation document lists what holds and what does not.

**Recommendations**: test split (2023, 42,904 users), run once
([recommendation](docs/recommendation.md)):

| model | NDCG@10 | warm users | cold users |
|---|---|---|---|
| all-time popularity | 0.0039 | 0.0034 | 0.0053 |
| 90-day popularity | 0.0195 | 0.0182 | **0.0229** |
| **LambdaMART** over 3 candidate generators | **0.0235** (+20%, p = 0.0001) | **0.0247** (+36%) | 0.0204 |

**Serving**: p95 at ~15 requests/s, API in Docker on a laptop CPU
([observability](docs/observability.md)): search 110 ms, recommend ~70 ms,
events 22 ms. A replay of 21,847 real interactions with duplicate, late
and malformed events rejected every malformed event, failed no job, and
every user profile matched a one-pass batch build ([events](docs/events.md)).

## Architecture

```mermaid
flowchart LR
    A[Amazon Reviews<br/>2023] --> B[(Postgres<br/>raw → dbt → marts)]
    B --> C[BM25 index]
    B --> D[(pgvector HNSW<br/>text + image)]
    B --> E[LightGBM ranker<br/>MLflow @champion]
    C & D & E --> F[FastAPI]
    F -->|event + job<br/>one transaction| G[(app.events, app.jobs)]
    G --> H[Worker] --> I[(user profiles)] --> F
    J[Streamlit demo] --> F
    F -.-> K[Prometheus / Grafana]
```

Design, request paths with per-stage latency, failure handling, the
decisions with their alternatives, and scaling to 10× and 100× traffic:
[docs/system-design.md](docs/system-design.md).

## Running it

```bash
pip install -r requirements.txt
make db download load dbt        # Postgres + pgvector, data, raw → marts
make index images vectors        # BM25, product photos, embeddings (images take a night)
make serving-model               # train, evaluate, register, promote if not worse
make api                         # API :8000, worker, demo :8501, Grafana :3000
make share                       # temporary public link to the demo
```

No real data at hand? `make sample` writes a small synthetic set in the
same format, then `make load dbt DATA_DIR=data/sample` (this is what CI
runs). `make help` lists every target.

| command | what it does |
|---|---|
| `make search Q="zelda botw" S=hybrid` | search from the terminal |
| `make eval-search SET=holdout` | all search systems on the labelled queries, with significance tests |
| `make recommend` | candidate generators and LambdaMART on the validation split |
| `make simulate-small` | replay real interactions as events with injected faults |
| `make load-test` | Locust against the API; watch it in Grafana |
| `make models`, `make rollback V=2` | registered ranker versions and rollback |

## Documentation

| document | contents |
|---|---|
| [system-design.md](docs/system-design.md) | architecture, data model, consistency, decisions, scaling, limits |
| [evaluation.md](docs/evaluation.md) | protocol, search results, label quality, holdout test |
| [recommendation.md](docs/recommendation.md) | candidate generators, features, ranker, results |
| [events.md](docs/events.md) | outbox, worker, fault injection and replay |
| [api.md](docs/api.md) | endpoints and design notes |
| [observability.md](docs/observability.md) | metrics, dashboard, load tests, latency decisions |
| [mlops.md](docs/mlops.md) | MLflow tracking, promotion gate, rollback, CI |
| [decisions/](docs/decisions/) | dataset, encoders, deployment |
| [ROADMAP.md](ROADMAP.md) | what was planned, what changed, what is next |

## Layout

| folder | contents |
|---|---|
| `ingest/` | download and idempotent load into Postgres |
| `dbt/` | raw → staging → intermediate → marts, with tests |
| `embed/` | text and image encoders, vector tables |
| `search/` | BM25, dense, fusion and hybrid search |
| `recommenders/` | snapshots, candidate generators, features, LambdaMART, MLflow |
| `api/` | FastAPI service and metrics |
| `pipeline/` | event store, worker, profiles, simulator |
| `eval/` | metrics, search labels, agreement, LLM judge |
| `demo/` | Streamlit demo |
| `monitoring/`, `loadtest/` | Prometheus and Grafana config, Locust |
| `deploy/` | public link script, cloud VM retry script |
| `tests/` | pytest, run in CI against Postgres + pgvector |

## Context

Vitrin follows up on an IEEE BigData 2026 paper (Atay, Öztürk, Toroslu,
Karagöz) that found product images add little over titles for LLM-based
ranking. Here the question is asked again with embeddings over the full
catalog and for cold-start items. The answer is mostly the same: images
help only when the text is short (title only).
