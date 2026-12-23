# 0002: Embedding models and the multimodal question

Status: accepted (week 5)

## Context

The IEEE BigData 2026 paper (Atay, Ozturk, Toroslu, Karagoz) compared
titles, titles + images and titles + image descriptions as inputs to a
training-free LLM ranker over five Amazon domains. Visual information gave
no clear overall gain; in Video Games, titles alone scored highest
(NDCG@3 0.707 vs 0.699 with images). The paper's stated limits: ranking
among five candidates rather than full-catalog retrieval, and no cold-start
items or catalogs with missing content.

The paper does not use embeddings or a vector fusion method, so Vitrin
needs its own choice of encoders and fusion.

## Decision

- Text: `BAAI/bge-small-en-v1.5` (384 dims). Small enough for an M1 laptop,
  strong on retrieval benchmarks for its size, English-only catalog.
- Image: OpenCLIP `ViT-B-32` / `laion2b_s34b_b79k` (512 dims). Its text
  tower puts queries in the same space as photos, so image-only search is
  possible.
- Fusion: weighted sum of per-query rescaled similarities
  (`alpha * text + (1 - alpha) * image`), alpha = 0.5 fixed in advance.
  Equivalent to concatenating weighted normalised vectors, but alpha can be
  changed without recomputing anything.
- Images: the MAIN image, "large" variant, resized to 256px on download.
- No generated image descriptions: one LLM call per product (137k) is
  expensive, and descriptions did not beat titles in Video Games in the paper.

## The question Vitrin tests

Does the paper's finding hold in embedding-based full-catalog search and,
in week 6, for recommending cold-start products? Either answer is useful:
confirmation strengthens the paper's conclusion, a different result shows
where the setting matters.

## Consequences

- Vectors live in `features.text_title`, `features.text_full`,
  `features.image_clip` with HNSW indexes; recomputing is `make vectors`.
- Changing an encoder means recomputing its vectors and relabelling any new
  products it brings into the judgment pool.
