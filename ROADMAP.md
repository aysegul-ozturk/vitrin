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
