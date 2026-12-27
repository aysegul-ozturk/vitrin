# Vitrin — Design Doc (step 1 draft, superseded by system-design.md)

## Problem
Search and recommendation are usually separate systems, but both pick the best ~10 items for a user out of a large catalog. Vitrin serves both from one candidate generation + ranking + evaluation backbone.

## Goals
- Hybrid search (BM25 + dense) and personalized recommendations over one product catalog
- Reproducible offline evaluation (Recall@K, NDCG@K, coverage) with time-based split
- Served via API, deployed on a single VM, monitored

## Non-goals
- Kubernetes, microservices, message queues (Postgres jobs table instead)
- Real users / real personal data
- Multiple categories in MVP

## Metrics
- Offline: Recall@K, NDCG@K, coverage vs. popularity baseline
- Online (simulated): p95 latency < 150 ms

## Data
Amazon Reviews 2023, Video_Games (switched from All_Beauty, which was too sparse after k-core; see decisions/0001-dataset-video-games.md and data-notes.md).

## Open questions
- ~~Is All_Beauty dense enough for personalization, or move to a larger category?~~ No: moved to Video_Games (decisions/0001).
