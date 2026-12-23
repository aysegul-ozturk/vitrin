import os

import numpy as np
import psycopg
import pytest
from PIL import Image

from embed.build import full_text
from embed.images import resize_and_save
from embed.load import load_vectors
from eval.search_judgments import read_query_types
from search.dense import FusionSearch, VectorSearch, minmax
from search.hybrid import HybridSearch, PopularityRerank, rrf

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")


class FakeEngine:
    def __init__(self, name, results):
        self.name, self.results = name, results

    def search(self, query, k=10):
        return self.results[:k]


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert [i for i, _ in fused][:2] in (["a", "b"], ["b", "a"])
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert {i for i, _ in fused} == {"a", "b", "c", "d"}


def test_minmax_keeps_missing_values():
    assert minmax([1.0, None, 3.0]) == [0.0, None, 1.0]
    assert minmax([2.0, 2.0]) == [1.0, 1.0]


def test_popularity_breaks_ties():
    # case and game score almost the same; "other" is far below and sets the scale
    base = FakeEngine("bm25", [("case", 5.0, "Zelda case"), ("game", 4.9, "Zelda game"), ("other", 1.0, "x")])
    ratings = {"case": 10, "game": 50000, "other": 5}
    reranked = PopularityRerank("pop", base, ratings, beta=0.3).search("zelda", k=2)
    assert [p for p, _, _ in reranked] == ["game", "case"]
    # beta = 0 keeps the base order
    assert PopularityRerank("pop", base, ratings, beta=0).search("zelda", k=1)[0][0] == "case"


def test_hybrid_merges_titles_and_ranks():
    a = FakeEngine("a", [("p1", 9, "one"), ("p2", 8, "two")])
    b = FakeEngine("b", [("p2", 0.9, "two"), ("p3", 0.8, "three")])
    out = HybridSearch("h", [a, b]).search("q", k=3)
    assert out[0][0] == "p2" and {p for p, _, _ in out} == {"p1", "p2", "p3"}


def test_full_text_skips_missing_fields():
    assert full_text("Zelda", None, "open world", None) == "Zelda. open world"
    assert full_text("Pad", "HORI", None, None) == "Pad. Brand: HORI"


def test_resize_and_save(tmp_path):
    import io

    buf = io.BytesIO()
    Image.new("RGB", (1000, 500), "red").save(buf, "PNG")
    path = tmp_path / "x.jpg"
    resize_and_save(buf.getvalue(), path)
    assert Image.open(path).size == (256, 128)
    tiny = io.BytesIO()
    Image.new("RGB", (20, 20)).save(tiny, "PNG")
    with pytest.raises(ValueError):
        resize_and_save(tiny.getvalue(), tmp_path / "y.jpg")


def test_query_types(tmp_path):
    f = tmp_path / "q.txt"
    f.write_text("# intro\n# --- titles\nzelda\n\n# --- accessories\nps5 controller\n")
    assert read_query_types(f) == {"zelda": "titles", "ps5 controller": "accessories"}


@pytest.fixture
def conn():
    with psycopg.connect(DSN, autocommit=True) as c:
        yield c
        c.execute("drop schema if exists test_features cascade")


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_vector_search_and_fusion(conn):
    ids = ["game", "case", "photo_only"]
    text = np.stack([unit([1, 0, 0]), unit([0.9, 0.1, 0]), unit([0, 0, 1])])
    image = np.stack([unit([0, 1]), unit([1, 0])])  # no image for photo_only
    load_vectors(conn, "t", ids, text, schema="test_features")
    load_vectors(conn, "i", ids[:2], image, schema="test_features")
    titles = {a: a.upper() for a in ids}

    text_search = VectorSearch("t", "t", lambda q: unit([1, 0, 0]), titles, conn, schema="test_features")
    image_search = VectorSearch("i", "i", lambda q: unit([1, 0]), titles, conn, schema="test_features")
    assert [p for p, _, _ in text_search.search("q", k=2)] == ["game", "case"]
    assert text_search.search("q", k=1)[0][1] == pytest.approx(1.0, abs=1e-5)
    assert image_search.search("q", k=1)[0][0] == "case"

    text_only = FusionSearch("f", text_search, image_search, alpha=1.0).search("q", k=3)
    assert text_only[0][0] == "game"
    image_heavy = FusionSearch("f", text_search, image_search, alpha=0.2).search("q", k=3)
    assert image_heavy[0][0] == "case"
    assert {p for p, _, _ in image_heavy} == set(ids)
