# 0001 — Switch the dataset from All_Beauty to Video_Games

**Date:** 2026-12-21 · **Status:** accepted

## Context

Week 2's data quality mart on the real All_Beauty data (k-core: users ≥ 2, products ≥ 5):

| Metric | Value |
|---|---|
| Reviews | 694,252 |
| Interactions after k-core | 17,495 (2.5%) |
| Users / products after k-core | 5,925 / 1,818 |
| Train / val / test interactions | 14,362 / 1,000 / 2,133 |
| Test users without train history | 644 |

Most surviving users have exactly 2 interactions: one in train and one in test. A 1,000-interaction validation set is too small to tell models apart reliably. The catalog itself (112,590 products, all with images) is fine for search.

## Decision

Use the Video_Games category (4.6M reviews, 137.2K products in the dataset's published statistics). The pipeline is unchanged; the category is a parameter (`CATEGORY` in the Makefile, `VITRIN_CATEGORY` for the loader).

## Consequences

- Load and k-core take longer (about 6.5× more reviews).
- Split dates must be chosen again from the new `mart_data_quality`.
- MovieLens is a candidate second dataset later (thesis follow-up). It has no product images or descriptions, so it would serve the recommendation benchmarks, not multimodal search.
