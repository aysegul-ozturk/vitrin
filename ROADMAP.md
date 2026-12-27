# Roadmap

Scope is frozen after step 6: no new features go into the MVP. Ideas go
here and are picked up only after step 12, or when a measured need
appears.

## Planned for step 10 (deploy and CI)

- **MLflow** (local file store, no separate server): log parameters,
  metrics and the model from `recommenders/experiment.py` and
  `recommenders/train_serving.py`; register the served ranker and load it
  in the API by the `champion` alias instead of a file path; in CI, promote
  a new model to `champion` only if it does not score below the current
  one. Gives model versioning and rollback. Deferred from step 7 because
  there are few experiments so far and steps 8-9 close larger gaps.
- **Streamlit demo** (planned in the MVP tech table, so not new scope): a
  thin client of the API with three views:
  1. search: one query, two systems side by side (e.g. bm25 vs
     fusion_full_image), showing the step 5 finding at a glance;
  2. recommendations for a chosen user with the "why this product" reasons;
  3. live event: "buy" a product, watch it pass through the worker and the
     recommendations change (step 8).
  Deployed with the live demo in step 10; the README GIF and demo video in
  step 12 are recorded from it. Streamlit over React: pure Python, about
  half a day, and the project's weight is on the backend and ML.

## Planned for step 12 (presentation)

- **Final system design document** (`docs/system-design.md`), written from
  the system as built, replacing the step 1 draft in `docs/design.md` as
  the main reference:
  - architecture diagram, left to right: raw data, dbt layers, embeddings
    and indexes, candidate generation and ranking, API, events, worker,
    monitoring;
  - request paths with measured latency per stage (search, recommend,
    events) and the offline paths (batch build, training, evaluation);
  - data model: schemas and tables, keys, what is recomputed and when;
  - consistency and failure handling: idempotency, transactional outbox,
    at-least-once jobs, late and malformed events, readiness;
  - the decisions and their alternatives (Postgres + pgvector vs a vector
    database, jobs table vs Kafka, LambdaMART vs neural rankers, single VM
    vs Kubernetes), each with the measurement or constraint behind it;
  - scaling: capacity of the current setup from the step 9 load tests, and
    what would change at 10x and 100x traffic or catalog size (read
    replicas, multiple API processes, sharded or dedicated ANN index,
    message queue, feature store, online learning);
  - known limits and open problems from the evaluations.
  Doubles as preparation for system design interviews.

## After the MVP

- Serve recent popularity directly to users without history (the ranker
  loses to it on cold users on both validation and test).
- Train the ranker on more than one 90-day window, or on a window from the
  same season as the evaluated period, to reduce seasonal shift.
- Better candidate generators: the ranker can only reorder what they find.

- Re-ranker over hybrid search candidates (hybrid has the best Recall@50
  but not the best NDCG@10; see docs/evaluation.md).
- Query rewriting for abbreviations ("zelda botw") with an LLM, compared
  against the no-LLM baseline.
- Deduplicate listings of the same product in search results.
- Tune fusion alpha and generator depths on a separate query set.
- Two-tower retrieval and a session-based sequential recommender.
- MovieLens as a second dataset (continues the thesis work).
