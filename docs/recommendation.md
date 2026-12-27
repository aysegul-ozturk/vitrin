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

## Results on the validation split (30,988 users, 2022 Q4)

| model | recall@10 | recall@100 | ndcg@10 | ndcg@10 warm | ndcg@10 cold | new-item recall@100 |
|---|---|---|---|---|---|---|
| popularity (all time) | 0.0080 | 0.0376 | 0.0044 | 0.0040 | 0.0052 | 0 |
| recent_popularity (90 days) | 0.0284 | 0.1229 | 0.0140 | 0.0137 | **0.0149** | 0 |
| cooc | 0.0148 | 0.0603 | 0.0082 | 0.0055 | 0.0149 | 0 |
| content_text_all | 0.0166 | 0.0622 | 0.0090 | 0.0067 | 0.0149 | 0.0263 |
| content_text_last5 | 0.0169 | 0.0632 | 0.0093 | 0.0070 | 0.0149 | **0.0276** |
| content_image_last5 | 0.0126 | 0.0513 | 0.0068 | 0.0035 | 0.0149 | 0.0157 |
| content_fused_last5 | 0.0161 | 0.0589 | 0.0087 | 0.0062 | 0.0149 | 0.0225 |
| content_fused_all | 0.0157 | 0.0582 | 0.0086 | 0.0060 | 0.0149 | 0.0214 |
| **lambdamart** | **0.0378** | **0.1246** | **0.0216** | **0.0247** | 0.0139 | 0.0219 |

Cold users get recent popularity from every generator (fallback), hence the
identical cold column. Warm users by history length (NDCG@10):

| model | 1 (10,404) | 2-4 (7,868) | 5-20 (3,413) | 21+ (428) |
|---|---|---|---|---|
| recent_popularity | 0.0142 | 0.0136 | 0.0129 | 0.0072 |
| content_text_all | 0.0080 | 0.0067 | 0.0035 | 0.0005 |
| content_text_last5 | 0.0080 | 0.0067 | 0.0047 | 0.0083 |
| lambdamart | 0.0237 | 0.0259 | 0.0251 | 0.0244 |

Paired randomization tests (per-user NDCG@10, 10,000 trials; Bonferroni
threshold for the five pre-registered comparisons: 0.01):

| baseline | candidate | users | difference | p |
|---|---|---|---|---|
| popularity | recent_popularity | 30,988 | +0.0097 | 0.0001 |
| recent_popularity | cooc | 30,988 | -0.0059 | 0.0001 |
| content_text_all | content_text_last5 | 22,113 | +0.0003 | 0.023 |
| content_text_last5 | content_fused_last5 | 22,113 | -0.0008 | 0.020 |
| cooc | lambdamart | 30,988 | +0.0134 | 0.0001 |

Findings:

- **Recency dominates.** 90-day popularity is three times all-time
  popularity, and the ranker's most important features are recency ones
  (days since the item's last interaction, 90-day popularity, item age).
  Video game demand follows releases.
- **No single personalised generator beats recent popularity**, even for
  warm users: half of them have one earlier purchase, which says little.
- **LambdaMART combines the signals**: +54% NDCG@10 over recent popularity
  overall and +80% for warm users, stable across history lengths. For cold
  users it is slightly below recent popularity (0.0139 vs 0.0149): their
  candidates come only from popularity, and re-ranking them has nothing
  personal to use.
- **Last 5 vs whole history** (the paper's question): last 5 is slightly
  better overall (not significant after correction), and clearly better for
  users with 21+ items (0.0083 vs 0.0005), where averaging the whole
  history blurs the user vector. This matches the paper's finding that the
  last five items are a strong baseline.
- **The image does not help recommendation.** Fused text + image is
  slightly worse than text alone for warm users (not significant after
  correction), image alone is the weakest content model, and for new items
  text recovers more (recall@100 0.028 vs 0.016 for images). Together with
  search (the image helped only title-only vectors), the evidence agrees
  with the paper: with rich text, product photos add little.
- **New items**: only content vectors can recommend products first seen in
  the period (973 of the targets); text vectors find 2.8% of them in the
  top 100, the others none.
- **Candidate generation is the ceiling**: only 4,766 of 28,324 training
  users had a label among their candidates, and LambdaMART's Recall@100
  (0.125) is close to the candidates' reach. Better generators, not a
  better ranker, are the next lever (ROADMAP.md).

The ranker-vs-recent-popularity comparison was added to the test after this
run, because recent popularity turned out to be the strongest generator.
The test split is run once with these settings.

## Results on the test split (42,904 users, 2023 onward), run once

| model | recall@10 | recall@100 | ndcg@10 | ndcg@10 warm | ndcg@10 cold | new-item recall@100 |
|---|---|---|---|---|---|---|
| popularity | 0.0069 | 0.0408 | 0.0039 | 0.0034 | 0.0053 | 0 |
| recent_popularity | 0.0353 | 0.1232 | 0.0195 | 0.0182 | **0.0229** | 0 |
| cooc | 0.0171 | 0.0631 | 0.0101 | 0.0053 | 0.0229 | 0 |
| content_text_last5 | 0.0184 | 0.0640 | 0.0106 | 0.0060 | 0.0229 | **0.0325** |
| content_image_last5 | 0.0160 | 0.0534 | 0.0092 | 0.0041 | 0.0229 | 0.0221 |
| content_fused_last5 | 0.0183 | 0.0612 | 0.0104 | 0.0056 | 0.0229 | 0.0306 |
| **lambdamart** | **0.0415** | **0.1314** | **0.0235** | **0.0247** | 0.0204 | 0.0294 |

| baseline | candidate | difference | p |
|---|---|---|---|
| popularity | recent_popularity | +0.0156 | 0.0001 |
| recent_popularity | cooc | -0.0094 | 0.0001 |
| content_text_all | content_text_last5 | +0.0002 | 0.048 |
| content_text_last5 | content_fused_last5 | -0.0003 | 0.19 |
| cooc | lambdamart | +0.0134 | 0.0001 |
| recent_popularity | lambdamart | +0.0040 | 0.0001 |

What held and what did not:

- **Held**: LambdaMART is the best model (+20% NDCG@10 over recent
  popularity, +36% for warm users, significant); recency beats all-time
  popularity; no personalised generator beats recent popularity alone; the
  image does not improve on text, including for new items (text 3.3% vs
  image 2.2% recall@100).
- **Smaller than on validation**: the ranker's gain over recent popularity
  fell from +54% to +20%. Two likely reasons: the ranker for the test run is
  trained on October-December 2022, the holiday season, whose purchases
  differ from January-March; and early stopping kept only 18 trees (75 on
  validation). Recent popularity itself was stronger in the test period.
- **Cold users**: the ranker is worse than recent popularity for users
  without history (0.0204 vs 0.0229), as on validation. Sending cold users
  to recent popularity, a rule suggested by the validation run, would give
  about 0.0242 overall by arithmetic on these numbers; it was not applied
  before the test run, so the reported figure stays 0.0235.
- **Last 5 vs whole history**: the large validation gap for 21+ items
  (0.0083 vs 0.0005) shrank to 0.0032 vs 0.0024 on test; with ~430 such
  users per split this subgroup is too small for a firm conclusion. Overall
  the difference is tiny and not significant after correction.
