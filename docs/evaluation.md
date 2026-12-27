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

**Who labels:** labelling ~500 results by hand was too slow, so the judgments were produced with an LLM (Claude) from an exported pool (`python -m eval.export_pool` → `eval/search_pool.csv`), following the grading rules above and the detailed rules in `eval/labeling_guidelines.md`. A random sample is then graded by hand without seeing the LLM grade (`python -m eval.audit_labels`, saved to `eval/search_audit.csv`) and the agreement rate is reported next to the search results. Any later LLM judge (step 11) is compared against these human audit grades, not against the LLM labels.

These are judgments on ~50 queries: good for comparing systems, not a precise absolute number. Later the same queries can be labelled by an LLM and checked against these human labels (step 11).

## Step 5: dense, multimodal and hybrid search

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

### Step 5 results (Video_Games, 47 queries, 1,816 judgments)

Label quality (human audit, grades hidden from the auditor):

| Audit | Pairs | Exact agreement | Relevant vs not |
|---|---|---|---|
| Round 1, before rule revision | 51 | 63% | 94% |
| Round 1, after rule revision (optimistic: rules revised after seeing these) | 51 | 75% | 100% |
| Round 2, new judgments only (unbiased) | 50 | 82% | 96% |

Most disagreements are the human grading accessories of the searched item as 2 where the rules say 1.

| system | ndcg@10 | recall@50 | mrr@10 |
|---|---|---|---|
| bm25 | 0.710 | 0.512 | 0.654 |
| bm25_pop | 0.731 | 0.525 | 0.697 |
| dense_title | 0.796 | 0.557 | 0.838 |
| dense_full | 0.855 | 0.575 | 0.898 |
| clip_image | 0.727 | 0.471 | 0.712 |
| fusion_title_image | 0.849 | 0.596 | 0.894 |
| fusion_full_image | **0.886** | 0.624 | **0.904** |
| hybrid | 0.817 | **0.707** | 0.802 |

NDCG@10 by query type:

| system | title (10) | title+platform (5) | accessory (10) | genre (6) | attribute (5) | retro (5) | misspelling (5) | vague (1) |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.707 | 0.797 | 0.736 | 0.622 | 0.774 | 0.864 | 0.509 | 0.505 |
| dense_title | 0.746 | 0.759 | 0.911 | 0.628 | 0.777 | 0.925 | 0.803 | 0.723 |
| dense_full | 0.765 | 0.775 | 0.949 | 0.922 | 0.814 | 0.899 | 0.846 | 0.853 |
| clip_image | 0.792 | 0.671 | 0.815 | 0.477 | 0.615 | 0.727 | 0.878 | 0.779 |
| fusion_full_image | 0.911 | 0.840 | 0.924 | 0.863 | 0.741 | 0.909 | 0.930 | 1.000 |
| hybrid | 0.739 | 0.820 | 0.887 | 0.870 | 0.793 | 0.921 | 0.722 | 0.625 |

Findings:

- **The first-round BM25 score was inflated by single-system pooling.** With every system's top 10 judged, BM25's NDCG@10 fell from 0.91 to 0.71.
- **Dense retrieval beats BM25 by +0.15 NDCG@10**, most on accessories (keyword-stuffed accessory titles no longer outrank the product), misspellings (0.51 to 0.85) and genres.
- **Genre queries need the description**: title-only vectors score 0.63, full-text vectors 0.92; genre is rarely in the title.
- **The image helps only when the text is thin.** Title vectors + image: +0.053 (p = 0.048); full-text vectors + image: +0.030 (p = 0.29, not significant). When descriptions and features are available, the photo adds little, which agrees with the IEEE BigData paper's finding that images gave no clear gain over text. With titles only, the image fills part of the gap, most on title queries. A possible but unverified reason is CLIP reading the title printed on the box art.
- **CLIP alone is weak on genres and attributes** (0.48, 0.62) but strong on misspellings (0.88).
- **Hybrid (RRF) has the best Recall@50 but not the best ranking**: BM25's accessory matches enter the top 10. It is a good candidate generator for a re-ranker.
- **Platform-specific queries still favour keyword matching** ("ps5", "xbox series x").
- **Known failure**: abbreviations no system knows ("zelda botw") and proper nouns with a common meaning ("elden ring ps5" brings rings in dense and CLIP).

Paired randomization test on per-query NDCG@10 (10,000 trials, two-sided):

| baseline | candidate | difference | p-value |
|---|---|---|---|
| bm25 | bm25_pop | +0.020 | 0.010 |
| bm25 | dense_full | +0.145 | 0.002 |
| dense_title | dense_full | +0.060 | 0.103 |
| dense_title | fusion_title_image | +0.053 | 0.048 |
| dense_full | fusion_full_image | +0.030 | 0.289 |
| dense_full | hybrid | -0.039 | 0.077 |

Six comparisons were fixed in advance. With a Bonferroni correction (0.05 / 6 = 0.0083) only dense vs BM25 is significant; popularity (0.010) and the image on title vectors (0.048) are suggestive, not established. The full-text gain over titles (+0.060) comes almost entirely from the six genre queries and is not significant overall.

Caveats: 47 queries is a small sample. Genre (6) and vague (1) rows are too small to read on their own. Judgments come from an LLM with 82% exact agreement with a human.

## Step 11: label quality and a 200-query test set

### How good are the LLM labels? (`make agreement`)

All 1,816 judgments so far were made by an LLM in a chat session. Against
the 101 pairs a human graded blind:

| audit | pairs | queries | exact | relevant vs not | kappa | quadratic kappa [95% CI] | binary kappa |
|---|---|---|---|---|---|---|---|
| round 1 | 51 | 34 | 75% | 100% | 0.49 | 0.56 [0.29, 0.76] | 1.00 |
| round 2 | 50 | 32 | 82% | 96% | 0.64 | 0.64 [0.21, 0.91] | 0.73 |
| all | 101 | 42 | 78% | 98% | 0.57 | 0.60 [0.35, 0.81] | 0.79 |

| LLM \ human | 0 | 1 | 2 |
|---|---|---|---|
| 0 | 4 | 0 | 2 |
| 1 | 0 | 21 | 18 |
| 2 | 0 | 2 | 54 |

- The labels are reliable on relevant vs not (98%, binary kappa 0.79) and
  moderate on the 1-vs-2 line (quadratic kappa 0.60).
- The error is one-sided: 18 of 22 disagreements are the LLM grading 1
  where the human grades 2. The LLM is stricter than the human about
  what counts as the target.
- 101 pairs is too few for a tight estimate: the interval on quadratic
  kappa spans 0.35 to 0.81. Intervals come from a bootstrap over queries,
  because pairs of one query are not independent.
- Round 1 is optimistic (the rules were revised after it); round 2 is the
  unbiased estimate.
- The human grader is not a gaming expert. Most grades were given with
  care, but some products the grader did not know may be graded
  inconsistently. So the human grades are a noisy reference, not ground
  truth, and the agreement figures are rough. Noise in the reference
  usually pulls kappa down, so the true agreement could be somewhat higher
  or lower; the data cannot say which.

Because the error is one-sided, it could favour some systems: a system
that returns more "1 by the LLM, 2 by the human" items (accessories, other
editions) is underrated. `make eval-search-sensitivity` reruns the
comparison with every 1 counted as 2 (`lenient`, closer to the human) and
as 0 (`strict`). A conclusion is kept only if it holds under all three.

### The holdout set (pre-registered)

`eval/search_queries.txt` now has 200 queries. The first 47 are the
development set: they were used to choose the fusion depth and the default
system, so results on them are optimistic. The 153 below the
`# === set: holdout` header were written in step 11 before any system was
run on them, in the same type mix (title 20, title+platform 20, accessory
20, genre 19, attribute 20, retro 15, misspelling 20, vague 19).

Plan, fixed before the holdout results exist:

1. **Labels.** `eval/llm_judge.py` is a scripted judge: the same
   guidelines, a fixed prompt, a fixed model, temperature 0, every answer
   cached. It is first run on the 101 audited pairs (`make judge-audit`).
   It replaces the chat-session labelling for the new pool only if its
   quadratic kappa with the human is not lower than the session labels'
   (0.60); otherwise the pool is labelled in a chat session as before.
2. **Audit round 3.** 100 judgments sampled from the holdout pool, graded
   blind by the human (`make audit ROUND=3 N=100`). Reported next to the results.
3. **Comparisons.** The same six pairs as in step 5, NDCG@10, paired
   randomization test, on the holdout set only (`--set holdout`).
   Bonferroni over six tests: significant if p < 0.0083.
4. **Expectations from the development set**, to be confirmed or not:
   dense beats BM25 (dev p = 0.002); the image helps a title-only text
   (dev p = 0.048, which would not pass Bonferroni); the image adds little
   on top of full text (dev +0.030, p = 0.29); hybrid trades NDCG for
   recall. Each is reported whatever the outcome.
5. **Robustness.** Each conclusion is rechecked with the lenient and
   strict grade maps.

### Step 1 outcome: the local judge failed the bar

The judge was run free and locally (Ollama, `qwen2.5:7b`, prompt
`30d08310cebb`) on the 101 audited pairs (`make judge-audit JUDGE=ollama`,
answers in `eval/llm_judge_audit.csv`):

| labels | pairs | exact | relevant vs not | kappa | quadratic kappa [95% CI] |
|---|---|---|---|---|---|
| chat session | 101 | 78% | 98% | 0.57 | 0.60 [0.35, 0.81] |
| local judge (qwen2.5:7b) | 101 | 47% | 78% | 0.07 | 0.14 [-0.02, 0.30] |

The two intervals do not overlap, so this is not noise: a 7B model does
not follow the guidelines well enough. By the pre-registered rule, the
holdout pool was labelled in a chat session as before. A paid judge with a
larger model (`JUDGE=anthropic`) was not tried, to keep the project free;
the script is ready for it.

The holdout pool has 5,830 new pairs, labelled with the round-3 rules
added to `eval/labeling_guidelines.md` (retro, attribute, "games like X",
need-based vague queries, gifts, setups and problems). Grade counts:
2,280 × 2, 2,727 × 1, 823 × 0. The share of 1s is high because need-based
queries ("something to keep my controller charged") return many items that
are in the right category but miss the need. `search_judgments.csv` now
holds 7,652 judgments, all with `labeler = claude-chat`.

### Step 2 outcome: no audit of the holdout labels

The round-3 audit was run (100 pairs) but discarded: the grader did not
know many of the games and said afterwards that those grades were given at
random. Random grades measure nothing, so the result (exact 59%, quadratic
kappa 0.31) is not reported as agreement and the rows were removed from
`eval/search_audit.csv` (they are still in git history, commit 8356519).
No replacement audit was done.

This is a deviation from the plan, and it leaves the holdout labels
unverified by a human. The new query types (needs, gifts, setups,
problems) are not covered by the round 1-2 audits either. What remains:

- The holdout labels follow the same guidelines and labeller as the
  development labels, whose audited agreement is the figure above.
- Known direction of the error: in rounds 1-2 the LLM graded 1 where the
  human graded 2. The lenient and strict grade maps (step 5 of the plan)
  test whether the conclusions depend on that line, so a conclusion is
  kept only if it survives both.
- The fix, if this project goes further: a blind audit by someone who
  knows the products, with an "unsure, skip" option.

### Holdout results (153 queries)

`make eval-search SET=holdout` and `make eval-search-sensitivity`. NDCG@10:

| system | as labelled | lenient (1→2) | strict (1→0) | recall@50 (as labelled) |
|---|---|---|---|---|
| bm25 | 0.675 | 0.912 | 0.507 | 0.536 |
| bm25_pop | 0.690 | 0.919 | 0.525 | 0.543 |
| dense_title | 0.724 | 0.893 | 0.602 | 0.537 |
| dense_full | 0.771 | 0.925 | 0.662 | 0.569 |
| clip_image | 0.620 | 0.835 | 0.461 | 0.451 |
| fusion_title_image | 0.788 | 0.942 | 0.679 | 0.624 |
| **fusion_full_image** | **0.809** | **0.957** | **0.702** | 0.634 |
| hybrid | 0.774 | 0.945 | 0.644 | **0.705** |

Strict scores 148 queries: 5 queries have no grade-2 product, so they
have no ideal ranking under that map.

Paired randomization test on NDCG@10, Bonferroni threshold p < 0.0083
(difference, p):

| comparison | as labelled | lenient | strict | holds under all three |
|---|---|---|---|---|
| bm25 → bm25_pop | +0.015, 0.0001 | +0.007, 0.015 | +0.018, 0.006 | no |
| bm25 → dense_full | +0.096, 0.0002 | +0.012, 0.58 | +0.156, 0.0001 | no |
| dense_title → dense_full | +0.048, 0.010 | +0.032, 0.062 | +0.061, 0.005 | no |
| dense_title → fusion_title_image | +0.065, 0.0002 | +0.049, 0.0005 | +0.077, 0.0009 | **yes** |
| dense_full → fusion_full_image | +0.038, 0.026 | +0.032, 0.020 | +0.040, 0.059 | no |
| dense_full → hybrid | +0.003, 0.86 | +0.020, 0.11 | −0.018, 0.40 | no |

**Against the pre-registered expectations:**

1. *Dense beats BM25*: confirmed with the labels as given and with strict
   grades, **not** with lenient grades (+0.012, p = 0.58). Both systems
   find products in the right area; dense's advantage is in putting the
   exact target (grade 2) above related items (grade 1). That is exactly
   the 1-vs-2 line where the labels are least certain, so by the rule
   this conclusion is not kept as robust. Part of the lenient result is a
   ceiling effect: with every 1 counted as 2, all systems score 0.84–0.96
   and differences shrink.
2. *The image helps a title-only text*: **confirmed**, and the only
   comparison significant under all three grade maps. On the development
   set it was p = 0.048 and would not have passed Bonferroni; the holdout
   set settles it.
3. *The image adds little on top of full text*: about +0.035 under every
   map, never significant (p 0.02–0.06). Consistent with "a small gain at
   most"; 153 queries are not enough to tell.
4. *Hybrid trades NDCG for recall*: half confirmed. Hybrid has the best
   recall@50 (0.705 vs 0.569 for dense_full), but no NDCG loss could be
   measured (differences of both signs, all p > 0.1). Recall was not
   tested for significance.

**Other findings:**

- fusion_full_image has the highest NDCG@10 under all three maps, but
  its gain over dense_full (+0.038) is not significant under any of them.
  That supports the step 9 decision to serve dense_full by default: the
  image side costs a second encoder and a second HNSW query (search p95
  970 vs 150 ms under load) for a gain the data cannot confirm. hybrid
  remains the option where recall matters.
- Full text hurts title+platform queries (dense_full 0.751 vs
  dense_title 0.891): long descriptions mention many platforms, which
  blurs the platform in the query. Fusion with the image recovers most of
  it (0.907).
- Vague, need-based queries are the weakest type for every system
  (0.47–0.61 as labelled). None of the systems understands a need yet.

**Caveats.** The holdout labels were not audited (see above), and every
conclusion rests on LLM labels whose agreement with a non-expert human is
roughly 0.60. The image result is the only one that survives the
sensitivity check; the rest should be read as "likely, depending on how
strictly relevance is defined".
