"""Label agreement statistics and the scripted judge (no API calls)."""
import json

import pytest

from eval.agreement import bootstrap, cohen_kappa, stats
from eval import llm_judge
from eval.search_run import select


def test_kappa_known_values():
    # Textbook example: 50 items, yes/yes 20, yes/no 5, no/yes 10, no/no 15 -> kappa 0.4
    a = [1] * 25 + [0] * 25
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohen_kappa(a, b, categories=(0, 1)) == pytest.approx(0.4)
    assert cohen_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1.0)
    # Values checked against sklearn.metrics.cohen_kappa_score
    llm, human = [0, 1, 1, 2, 2, 2, 1, 0], [0, 2, 1, 2, 1, 2, 2, 0]
    assert cohen_kappa(llm, human) == pytest.approx(0.4285714, abs=1e-6)
    assert cohen_kappa(llm, human, "quadratic") == pytest.approx(0.7142857, abs=1e-6)


def test_stats_and_query_bootstrap():
    rows = [{"query": f"q{i % 5}", "llm_grade": str(g), "human_grade": str(h)}
            for i, (g, h) in enumerate([(2, 2), (1, 2), (1, 1), (0, 0), (2, 2)] * 4)]
    s = stats([(int(r["llm_grade"]), int(r["human_grade"])) for r in rows])
    assert s["n"] == 20 and s["exact"] == pytest.approx(0.8) and s["relevant_vs_not"] == 1.0
    lo, hi = bootstrap(rows, "kappa_quadratic", trials=200)
    assert lo <= s["kappa_quadratic"] <= hi


def test_grade_maps_and_query_sets():
    judgments = {"a": {"p1": 2, "p2": 1, "p3": 0}, "b": {"p1": 1}}
    sets = {"a": "dev", "b": "holdout"}
    assert select(judgments, sets, "holdout") == {"b": {"p1": 1}}
    assert select(judgments, sets, "all", "lenient")["a"] == {"p1": 2, "p2": 2, "p3": 0}
    assert select(judgments, sets, "all", "strict")["b"] == {"p1": 0}


class FakeModel:
    """Grades by a keyword rule; can return broken JSON on the first call."""

    def __init__(self, broken_first=False):
        self.calls, self.broken_first = 0, broken_first

    def __call__(self, system, user):
        self.calls += 1
        assert "Query:" in user and "guidelines" in system
        if self.broken_first and self.calls == 1:
            return "Sure! Here are the grades:"
        ids = [line.split("id ")[1].split(":")[0] for line in user.splitlines() if line.startswith("- id ")]
        return "Grades:\n" + json.dumps([{"id": i, "grade": 2 if "game" in user.split(i + ":")[1].split("\n")[0]
                                          else 0} for i in ids])


@pytest.fixture
def cache(tmp_path):
    return llm_judge.Cache(tmp_path / "cache.jsonl")


ROWS = [{"query": "zelda", "parent_asin": f"A{n}", "title": "zelda game" if n % 2 else "zelda poster"}
        for n in range(20)]


def test_judge_batches_parses_and_caches(cache):
    model = FakeModel()
    grades = llm_judge.judge(ROWS, model, model="m", cache=cache, log=lambda *_: None)
    assert model.calls == 2  # 20 products, batches of 15
    assert grades[("zelda", "A1")] == 2 and grades[("zelda", "A2")] == 0
    again = FakeModel()
    assert llm_judge.judge(ROWS, again, model="m", cache=llm_judge.Cache(cache.path),
                           log=lambda *_: None) == grades
    assert again.calls == 0  # everything came from the cache file


def test_judge_retries_a_bad_answer(cache):
    model = FakeModel(broken_first=True)
    grades = llm_judge.judge(ROWS[:5], model, model="m", cache=cache, log=lambda *_: None)
    assert model.calls == 2 and len(grades) == 5


def test_parse_rejects_incomplete_answers():
    with pytest.raises(ValueError):
        llm_judge.parse_grades('[{"id": "A1", "grade": 2}]', ["A1", "A2"])
    with pytest.raises(ValueError):
        llm_judge.parse_grades('[{"id": "A1", "grade": 3}]', ["A1"])


def test_parse_accepts_structured_output_and_rejects_wrong_keys():
    assert llm_judge.parse_grades('{"grades": [{"id": "A1", "grade": 1}]}', ["A1"]) == {"A1": 1}
    with pytest.raises(ValueError):
        llm_judge.parse_grades('[{"product": "A1", "score": 1}]', ["A1"])
