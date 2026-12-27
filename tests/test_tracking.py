"""Model registry: registration, the promotion gate and rollback."""
from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("mlflow")
lgb = pytest.importorskip("lightgbm")

from recommenders import tracking  # noqa: E402

CUTOFF = datetime(2023, 4, 1)
WINDOW = "2023-04-01+90d"


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("VITRIN_MLFLOW", "1")
    monkeypatch.setenv("VITRIN_MLFLOW_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("VITRIN_MLFLOW_ARTIFACTS", (tmp_path / "artifacts").as_uri())


def booster(seed):
    rng = np.random.default_rng(seed)
    X, y = rng.normal(size=(60, 3)), rng.integers(0, 2, size=60)
    return lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4}, lgb.Dataset(X, y), 3)


def register(seed, ndcg, window=WINDOW):
    with tracking.run("test", run_name=f"seed {seed}"):
        return tracking.register_ranker(booster(seed), CUTOFF, ["a", "b", "c"], window,
                                        {"ndcg_at_10": ndcg})


def champion_version():
    current = tracking.champion()
    return current[0] if current else None


def test_first_version_becomes_champion():
    v1 = register(1, 0.020)
    assert tracking.promote(v1)[0]
    assert champion_version() == v1


def test_worse_model_is_not_promoted_and_better_one_is():
    v1 = register(1, 0.020)
    tracking.promote(v1)
    v2 = register(2, 0.015)
    promoted, reason = tracking.promote(v2)
    assert not promoted and "below the champion" in reason
    assert champion_version() == v1
    v3 = register(3, 0.023)
    assert tracking.promote(v3)[0]
    assert champion_version() == v3


def test_small_drop_within_tolerance_is_promoted():
    v1 = register(1, 0.0200)
    tracking.promote(v1)
    v2 = register(2, 0.0200 - tracking.TOLERANCE / 2)
    assert tracking.promote(v2)[0]


def test_scores_on_different_windows_are_not_compared():
    v1 = register(1, 0.020)
    tracking.promote(v1)
    v2 = register(2, 0.030, window="2023-07-01+90d")
    promoted, reason = tracking.promote(v2)
    assert not promoted and "not comparable" in reason
    assert tracking.promote(v2, force=True)[0]  # explicit override


def test_rollback_and_loading_the_champion():
    v1 = register(1, 0.020)
    tracking.promote(v1)
    v2 = register(2, 0.025)
    tracking.promote(v2)
    tracking.promote(v1, force=True)  # rollback
    assert champion_version() == v1
    model, cutoff = tracking.load_ranker()
    assert cutoff == CUTOFF
    X = np.random.default_rng(0).normal(size=(5, 3))
    assert np.allclose(model.predict(X), booster(1).predict(X))


def test_metric_names_are_valid():
    assert tracking.metric_name("lambdamart", "warm 21+", "ndcg@10") == "lambdamart.warm 21_.ndcg_at_10"
    flat = tracking.flatten_report({"m": {"all": {"ndcg@10": 0.1, "users": 5, "x": float("nan")}}})
    assert flat == {"m.all.ndcg_at_10": 0.1, "m.all.users": 5.0}


def test_disabled_tracking_is_a_no_op(monkeypatch):
    monkeypatch.setenv("VITRIN_MLFLOW", "0")
    with tracking.run("test") as run_id:
        assert run_id is None
        assert tracking.register_ranker(booster(1), CUTOFF, ["a"]) is None
