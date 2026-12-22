from eval.data import EvalData
from eval.run import evaluate
from recommenders.popularity import PopularityRecommender


def test_recommends_most_popular_unseen_items():
    model = PopularityRecommender(["p1", "p2", "p3", "p4"])
    assert model.recommend(seen=set(), k=2) == ["p1", "p2"]
    assert model.recommend(seen={"p1"}, k=2) == ["p2", "p3"]
    assert model.recommend(seen=set(), k=10) == ["p1", "p2", "p3", "p4"]


def test_evaluate_splits_warm_and_cold_users():
    data = EvalData(
        history={"u1": {"p1"}},
        targets={"u1": {"p2"}, "u2": {"p1"}},
        warm_users={"u1"},
        popular_items=["p1", "p2", "p3"],
        catalog_size=3,
    )
    results = evaluate(PopularityRecommender(data.popular_items), data, ks=(1,))
    # u1 has seen p1, so gets [p2] -> hit. u2 is cold and gets [p1] -> hit.
    assert results["all"]["users"] == 2
    assert results["warm"]["recall@1"] == 1.0
    assert results["cold"]["recall@1"] == 1.0
    assert results["coverage"]["coverage@1"] == 2 / 3
