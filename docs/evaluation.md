# Evaluation protocol

## Setup

- **Split:** global by time (`val_start`, `test_start` in `dbt/dbt_project.yml`). Models learn from the past and are scored on the future; a random split would leak future interactions into training.
  Video_Games: train < 2022-10-01, val = 2022 Q4 (~51k interactions), test = 2023-01-01 onward (~74k). Activity drops sharply after 2023 Q1 (the crawl ends in autumn 2023, and k-core removes users who arrived late with few reviews), so test is mostly 2023 Q1; the dates were picked so val and test are of similar size and test is the most recent data.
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

## Search evaluation

Search is judged by hand, because the dataset has no real search queries.

1. **Queries** live in `eval/search_queries.txt` (about 50, mixed types: exact titles, title + platform, accessories, broad genres, attributes, retro, misspellings).
2. **Labelling:** `make label` shows the top 20 results for each query and asks for a grade: 2 = exactly what was asked for, 1 = related (right franchise, wrong platform; right kind of accessory, wrong console), 0 = not relevant. Answers are saved to `eval/search_judgments.csv` after each one.
3. **Pooling:** the labelling tool collects results from every search system, so when dense or hybrid search is added, `make label` only asks about products not judged yet. All systems are then scored on the same judgments.
4. **Scoring:** `make eval-search` reports NDCG@10 (graded), Recall@50, MRR@10 and Judged@10. Unjudged results count as not relevant; Judged@10 shows how much of the top 10 was actually labelled, so a system with a low value is being scored pessimistically.

**Who labels:** labelling ~500 results by hand was too slow, so the judgments were produced with an LLM (Claude) from an exported pool (`python -m eval.export_pool` → `eval/search_pool.csv`), following the grading rules above and the detailed rules in `eval/labeling_guidelines.md`. A random sample is then graded by hand without seeing the LLM grade (`python -m eval.audit_labels`, saved to `eval/search_audit.csv`) and the agreement rate is reported next to the search results. Any later LLM judge (week 11) is compared against these human audit grades, not against the LLM labels.

These are judgments on ~50 queries: good for comparing systems, not a precise absolute number. Later the same queries can be labelled by an LLM and checked against these human labels (week 11).

## Week 5: dense, multimodal and hybrid search

Systems compared (`make systems` lists the ones that are ready; see `search/systems.py`):

| System | What it tests |
|---|---|
| bm25 | keyword baseline |
| bm25_pop | BM25 top 100 re-ranked with Amazon rating counts (beta = 0.3): does popularity fix accessories outranking the product? |
| dense_title | bge-small vectors of the title only (the paper's "title only" input) |
| dense_full | bge-small vectors of title + brand + features + description |
| clip_image | CLIP: query text vs product photo |
| fusion_title_image | dense_title + clip_image, alpha = 0.5 (the paper's "image + title") |
| fusion_full_image | dense_full + clip_image, alpha = 0.5 |
| hybrid | Reciprocal Rank Fusion of bm25 and dense_full |

alpha and beta were fixed before looking at results. Tuning them on the same 46 queries would overfit; a sensitivity check can be reported separately, clearly marked as such.

**Pooling round 2.** New systems return products that BM25 never did, so their top 10 is partly unjudged (Judged@10 below 1). Before comparing systems: `make export-pool` writes every unjudged result to `eval/search_pool.csv` (with the systems that found it), the new results are labelled with the same guidelines, and a fresh human audit is run on judgments the human has not seen (`make audit` skips audited pairs). Because the judgment pool grows, BM25's NDCG will fall: products it missed now count in the ideal ranking.

Results are reported overall and per query type (the `# --- type` headers in `eval/search_queries.txt`), since an overall average can hide differences between, for example, navigational and misspelled queries.
