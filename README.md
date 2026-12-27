# Vitrin

[![CI](https://github.com/aysegul-ozturk/vitrin/actions/workflows/ci.yml/badge.svg)](https://github.com/aysegul-ozturk/vitrin/actions/workflows/ci.yml)

Vitrin is an end-to-end product search and recommendation (retrieval) system built on the Amazon Reviews 2023 dataset with Postgres + pgvector, evaluated with Recall@K, NDCG@K and p95 latency.

## Layout

| Folder | Contents |
|---|---|
| `ingest/` | Downloading raw data and loading it into Postgres idempotently |
| `dbt/` | dbt models (raw → staging → mart) |
| `features/` | Feature and embedding generation |
| `eval/` | Evaluation (Recall@K, NDCG@K) |
| `api/` | Serving layer |
| `docs/` | Design doc and notes |
| `notebooks/` | Exploratory analysis |
| `tests/` | pytest tests |

## Running locally

```bash
pip install -r requirements.txt
make db                 # Postgres + pgvector on localhost:5433
make download           # Video_Games review + metadata files into data/
make load               # data/*.jsonl.gz -> raw schema (idempotent)
make dbt                # raw -> staging -> intermediate -> marts, plus all dbt tests
make eval               # popularity baseline on the validation split
make index              # BM25 search index over the catalog
make search Q="zelda switch"
make images             # product photos, resized (resumable, run overnight)
make vectors            # text + image embeddings into pgvector
make search Q="zelda botw" S=hybrid
make eval-search        # all search systems on the labelled queries
make recommend          # candidate generators + LambdaMART (docs/recommendation.md)
make serving-model      # train, evaluate, register; promote to @champion if not worse (docs/mlops.md)
make api                # API :8000, worker, demo :8501, Grafana :3000 (docs/api.md)
make share              # public https link to the demo while it runs (decision 0003)
make simulate-small     # replay real interactions as events with injected faults (docs/events.md)
make load-test          # Locust against the API; Grafana on localhost:3000 (docs/observability.md)
```

The dataset is the Amazon Reviews 2023 `Video_Games` category (see `docs/decisions/0001-dataset-video-games.md`). Another category: `make reset`, then `make download load dbt CATEGORY=<name>`.

No real data at hand (CI, quick checks)? `make sample` writes a small synthetic set in the same format; then `make load dbt DATA_DIR=data/sample`.

## Data layers

| Schema | Models | What happens |
|---|---|---|
| `raw` | `reviews`, `products` | JSON lines as loaded, keyed for idempotent reloads |
| `staging` | `stg_reviews`, `stg_products` | Typed columns, defensive casts, exact duplicates removed |
| `intermediate` | `int_interactions_kcore` | First interaction per (user, product); products without metadata dropped; iterative k-core (users ≥ 2, products ≥ 5) |
| `marts` | `fct_interactions`, `dim_products`, `item_popularity_train`, `mart_data_quality` | Global time split, full catalog for search, train-only popularity baseline, row counts per step |

Thresholds and split dates are dbt vars in `dbt/dbt_project.yml`. `mart_data_quality` shows what each step removes; use it to choose the split dates.

## Evaluation

Time-based split, binary relevance, history items excluded, warm and cold users reported separately. Metrics: Recall@K, NDCG@K, Hit@K, catalog coverage (K = 10, 50, 100). Details in `docs/evaluation.md`.
