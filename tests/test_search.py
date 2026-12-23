import math

import pytest

from eval.metrics import graded_ndcg_at_k, reciprocal_rank
from eval.search_judgments import append_judgment, read_judgments
from eval.search_run import evaluate_search
from search.bm25 import BM25Search, product_text

DOCS = [
    ("P1", "The Legend of Zelda: Breath of the Wild - Nintendo Switch", "open world adventure"),
    ("P2", "Xbox Wireless Controller - Carbon Black", "bluetooth controller"),
    ("P3", "DualSense Wireless Controller for PS5", "haptic feedback controller"),
    ("P4", "Mario Kart 8 Deluxe - Nintendo Switch", "racing game"),
]


@pytest.fixture
def engine():
    return BM25Search.build((pid, title, product_text(title, None, None, desc)) for pid, title, desc in DOCS)


def test_bm25_ranks_the_matching_title_first(engine):
    assert engine.search("zelda switch", k=2)[0][0] == "P1"
    assert engine.search("ps5 controller", k=1)[0][0] == "P3"


def test_bm25_drops_non_matching_products(engine):
    assert {pid for pid, _, _ in engine.search("zelda", k=4)} == {"P1"}


def test_bm25_query_of_only_stopwords_returns_nothing(engine):
    assert engine.search("the of for", k=3) == []


def test_bm25_save_and_load(engine, tmp_path):
    engine.save(tmp_path)
    loaded = BM25Search.load(tmp_path)
    assert loaded.search("mario kart", k=1)[0][0] == "P4"


def test_graded_ndcg():
    grades = {"a": 2, "b": 1}
    assert graded_ndcg_at_k(["a", "b"], grades, 10) == pytest.approx(1.0)
    # swapped: DCG = 1/1 + 3/log2(3); IDCG = 3/1 + 1/log2(3)
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert graded_ndcg_at_k(["b", "a"], grades, 10) == pytest.approx(expected)
    assert graded_ndcg_at_k(["x"], {"x": 0}, 10) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["x", "a"], {"a"}, 10) == 0.5
    assert reciprocal_rank(["x", "y"], {"a"}, 10) == 0.0


def test_judgments_roundtrip(tmp_path):
    path = tmp_path / "j.csv"
    append_judgment("zelda", "P1", 2, "Zelda", path)
    append_judgment("zelda", "P4", 0, "Mario Kart", path)
    assert read_judgments(path) == {"zelda": {"P1": 2, "P4": 0}}


def test_evaluate_search_uses_grades(engine):
    judgments = {"zelda switch": {"P1": 2, "P4": 1}, "no relevant": {"P2": 0}}
    summary, per_query = evaluate_search(engine, judgments)
    assert summary["queries"] == 1  # queries without any relevant product are skipped
    assert per_query["zelda switch"]["mrr@10"] == 1.0


def test_audit_agreement():
    from eval.audit_labels import agreement

    rows = [
        {"llm_grade": "2", "human_grade": "2"},
        {"llm_grade": "2", "human_grade": "1"},
        {"llm_grade": "0", "human_grade": "1"},
        {"llm_grade": "0", "human_grade": "0"},
    ]
    assert agreement(rows) == {"n": 4, "exact": 0.5, "relevant_vs_not": 0.75}


def test_paired_randomization_test():
    from eval.search_run import paired_randomization_test

    same = [0.5, 0.6, 0.7, 0.8]
    diff, p = paired_randomization_test(same, same, trials=500)
    assert diff == 0 and p == 1.0
    a = [0.2] * 30
    b = [0.8] * 30
    diff, p = paired_randomization_test(a, b, trials=2000)
    assert diff == pytest.approx(0.6) and p < 0.01
