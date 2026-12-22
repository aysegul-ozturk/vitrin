"""Hand-computed checks for the ranking metrics."""
import math

import pytest

from eval.metrics import catalog_coverage, hit_rate_at_k, ndcg_at_k, recall_at_k


def test_recall_counts_hits_over_relevant():
    assert recall_at_k(["a", "x", "y"], {"a", "b"}, k=3) == 0.5
    assert recall_at_k(["a", "b", "y"], {"a", "b"}, k=3) == 1.0
    assert recall_at_k(["x", "y", "a"], {"a", "b"}, k=2) == 0.0  # 'a' is at rank 3, outside k=2


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["a", "b", "x"], {"a", "b"}, k=3) == pytest.approx(1.0)


def test_ndcg_rewards_earlier_hits():
    # One relevant item: at rank 1 -> 1.0, at rank 2 -> 1/log2(3) ≈ 0.631
    assert ndcg_at_k(["a", "x"], {"a"}, k=2) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], {"a"}, k=2) == pytest.approx(1 / math.log2(3))


def test_ndcg_hand_computed():
    # relevant = {a, b}; hits at ranks 2 and 3.
    # DCG  = 1/log2(3) + 1/log2(4) = 0.6309 + 0.5 = 1.1309
    # IDCG = 1/log2(2) + 1/log2(3) = 1 + 0.6309 = 1.6309
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["x", "a", "b"], {"a", "b"}, k=3) == pytest.approx(expected)
    assert expected == pytest.approx(0.6934, abs=1e-4)


def test_ndcg_ideal_is_capped_at_k():
    # 3 relevant items but k=1: the best possible is 1 hit, so 1 hit at rank 1 is perfect.
    assert ndcg_at_k(["a"], {"a", "b", "c"}, k=1) == pytest.approx(1.0)


def test_empty_relevant_is_an_error():
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), k=1)
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], set(), k=1)


def test_hit_rate():
    assert hit_rate_at_k(["x", "a"], {"a"}, k=2) == 1.0
    assert hit_rate_at_k(["x", "a"], {"a"}, k=1) == 0.0


def test_catalog_coverage():
    recs = [["a", "b", "c"], ["a", "b", "d"]]
    assert catalog_coverage(recs, k=2, catalog_size=10) == 0.2  # {a, b}
    assert catalog_coverage(recs, k=3, catalog_size=10) == 0.4  # {a, b, c, d}
