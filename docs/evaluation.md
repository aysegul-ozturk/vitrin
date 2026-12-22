# Evaluation protocol

## Setup

- **Split:** global by time (`val_start`, `test_start` in `dbt/dbt_project.yml`). Models learn from the past and are scored on the future; a random split would leak future interactions into training.
- **Who is scored:** every user with at least one interaction in the evaluated split.
- **Ground truth:** the set of products that user interacted with in that split (binary relevance).
- **History:** everything before the split (train for val; train + val for test). History items are removed from that user's recommendations.
- **Slices:** `warm` = users with some history; `cold` = users with none. Reported separately because they are different problems.

## Metrics (eval/metrics.py)

| Metric | Question it answers |
|---|---|
| Recall@K | What share of the user's relevant products made it into the top K? |
| NDCG@K | Same, but a hit at rank 1 counts more than a hit at rank 10 (weight 1 / log2(rank + 1)), normalised by the best possible ranking |
| Hit@K | Did at least one relevant product make it into the top K? |
| Coverage@K | What share of the catalog does anyone see in their top K? |

K = 10, 50, 100. Recall@100 matters for candidate generation (is the right product in the pool the ranker sees?); NDCG@10 matters for the final ranking (is it near the top?).

## Running

```bash
make eval            # popularity on val -> results/popularity_val.{md,json}
make eval SPLIT=test
```

Use **val** while developing and choosing settings. Run **test** only to report final numbers; tuning on test makes the reported numbers optimistic.

## Baselines

| Model | Idea |
|---|---|
| `popularity` | Most interacted-with products in train, minus what the user has already seen |
