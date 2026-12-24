# Recommendation: candidates and ranking (step 6)

`make recommend` runs `recommenders/experiment.py` on the validation split.

## Pipeline

1. **Snapshot** (`recommenders/interactions.py`): everything is computed
   from the interactions strictly before a cutoff. `tests/test_point_in_time.py`
   adds future interactions and checks that snapshots, candidates and every
   feature stay identical.
2. **Candidate generators** (`recommenders/generators.py`), union of
   - item-item co-occurrence (top 100): items bought by the same users as
     the user's last 20 items, cosine-normalised, 100 neighbours per item;
   - content (top 100): user vector = mean of the fused text + image
     vectors of the last 5 items, nearest items by dot product;
   - recent popularity (top 50): most interacted items in the last 90 days.
   Already-bought items and products that do not exist yet (first
   interaction after the evaluated period) are never candidates.
3. **Features** (`recommenders/features.py`), one code path for training
   and serving: user-item similarities (text over all history, text / image /
   fused over the last 5 items), generator ranks and scores, all-time and
   90-day popularity, item age and days since its last interaction, user
   history length and recency, share of the user's history on the item's
   platform (`category_l2`), price and content flags.
   `rating_number` and `average_rating` are excluded: they are a 2023 crawl
   and would leak future popularity into a time-split evaluation.
4. **LambdaMART** (LightGBM lambdarank): trained on a snapshot 90 days
   before the cutoff with the next 90 days as labels, early-stopped on 10%
   of those users. The evaluated split is never used for training or
   early stopping.

## Evaluation

Every generator alone (with recent popularity filling lists that are too
short, e.g. for users without history) and the ranker are scored with
Recall@10/50/100, NDCG@10 and Hit@10, overall and by group:

- cold users (no history) and warm users by history length 1, 2-4, 5-20,
  21+. The IEEE BigData paper found that full-history profiles only helped
  for 21+ items, and that the last five items were a strong baseline;
  `content_text_all` vs `content_text_last5` asks the same question with
  embedding-based user vectors;
- new items (first interaction inside the evaluated split): only content
  vectors can recommend them, so this column shows what text and image add
  for cold-start products.

A paired randomization test on per-user NDCG@10 checks five comparisons
fixed in advance (see `COMPARISONS`).

## Choices and limits

- Exact nearest-neighbour search in numpy for offline evaluation; the API
  (step 7) uses the pgvector HNSW index, and step 9 measures the recall
  lost to the approximation.
- Fusion weight alpha = 0.5 and generator depths are fixed, not tuned on
  the validation split.
- The test split is run once, after decisions are made on validation
  (`make recommend-test`).
