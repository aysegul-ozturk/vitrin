"""Ranking metrics for top-K recommendation.

Every function scores ONE user: `recommended` is the ranked list the model
returned (best first), `relevant` is the set of items the user actually
interacted with in the evaluation period. Relevance is binary.
"""
import math
from typing import Iterable, Sequence


def recall_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the user's relevant items that appear in the top k.

    Example: relevant = {a, b}, top 3 = [a, x, y]  ->  1 / 2 = 0.5
    """
    if not relevant:
        raise ValueError("relevant must not be empty")
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k.

    A hit at rank r (1-based) is worth 1 / log2(r + 1): rank 1 counts 1.0,
    rank 2 counts 0.63, rank 10 counts 0.29. Summing gives DCG. Dividing by
    the best possible DCG (all relevant items at the top, at most k of
    them) gives a score between 0 and 1, so users with many and few
    relevant items are comparable.
    """
    if not relevant:
        raise ValueError("relevant must not be empty")
    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, item in enumerate(recommended[:k], start=1)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg


def hit_rate_at_k(recommended: Sequence[str], relevant: set[str], k: int) -> float:
    """1.0 if at least one relevant item is in the top k, else 0.0."""
    return 1.0 if any(item in relevant for item in recommended[:k]) else 0.0


def catalog_coverage(all_recommendations: Iterable[Sequence[str]], k: int, catalog_size: int) -> float:
    """Share of the catalog that appears in anyone's top k.

    A popularity model scores well on accuracy but recommends the same few
    items to everyone; coverage makes that visible.
    """
    shown = set()
    for recs in all_recommendations:
        shown.update(recs[:k])
    return len(shown) / catalog_size


def graded_ndcg_at_k(ranked: Sequence[str], grades: dict[str, int], k: int) -> float:
    """NDCG with graded relevance (used for search).

    grades: item -> 0 (not relevant), 1 (partly relevant), 2 (exactly right).
    Gain is 2**grade - 1, so an exact match (3) is worth three times a
    partial one (1). Items without a grade count as 0.
    """
    def gain(g):
        return 2 ** g - 1

    dcg = sum(gain(grades.get(item, 0)) / math.log2(rank + 1)
              for rank, item in enumerate(ranked[:k], start=1))
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
    idcg = sum(gain(g) / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """1 / rank of the first relevant item in the top k, or 0."""
    for rank, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            return 1 / rank
    return 0.0
