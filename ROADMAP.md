# Roadmap

Scope is frozen after week 6: no new features go into the MVP. Ideas go
here and are picked up only after week 12, or when a measured need
appears.

## After the MVP

- Re-ranker over hybrid search candidates (hybrid has the best Recall@50
  but not the best NDCG@10; see docs/evaluation.md).
- Query rewriting for abbreviations ("zelda botw") with an LLM, compared
  against the no-LLM baseline.
- Deduplicate listings of the same product in search results.
- Tune fusion alpha and generator depths on a separate query set.
- Two-tower retrieval and a session-based sequential recommender.
- MovieLens as a second dataset (continues the thesis work).
