# Vitrin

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
