"""Online recommendation: the same generators, features and ranker as the
offline experiment, for one user per request.

The base Snapshot is built once at startup from marts.fct_interactions.
Events received through the API after that are applied per request with
UserOverlay, which adds them to that user's history only; item
popularity and the other item features stay as of the base snapshot
(step 8 adds the worker that updates profiles incrementally).
"""
import json
from datetime import timedelta
from pathlib import Path

import numpy as np

from recommenders.features import FEATURES, ItemTable, build_features, candidates
from recommenders.generators import Catalog, ContentGenerator, CoocGenerator, PopularityGenerator
from recommenders.interactions import Snapshot
from search.timing import stage

MODEL_DIR = Path("data/models")
SERVING_MODEL = MODEL_DIR / "lambdamart_serving.txt"


class _Last:
    """user_last.get() with the newest event time for one user."""

    def __init__(self, base, user, last):
        self.base, self.user, self.last = base, user, last

    def get(self, u, default=None):
        if u == self.user and self.last is not None:
            return max(self.last, self.base.get(u, self.last))
        return self.base.get(u, default)


class _History:
    """history.get() that returns base history plus new items for one user."""

    def __init__(self, base, user, extra):
        self.base, self.user, self.extra = base, user, extra

    def get(self, u, default=None):
        if u == self.user:
            return list(self.base.get(u, [])) + self.extra
        return self.base.get(u, default)


class UserOverlay:
    """A Snapshot view with extra interactions for one user."""

    def __init__(self, base, user, events):
        self._base = base
        items = [i for i, _ in events]
        self.history = _History(base.history, user, items)
        self.user_last = _Last(base.user_last, user, max((t for _, t in events), default=None))
        self.cutoff = max([base.cutoff] + [t for _, t in events])

    def __getattr__(self, name):
        return getattr(self._base, name)

    def days_since(self, t):
        return (self.cutoff - t).total_seconds() / 86400 if t is not None else np.nan


def _json_number(x):
    """Missing feature values (NaN, e.g. no history) become null in JSON."""
    x = float(x)
    return None if np.isnan(x) else round(x, 6)


def serving_cutoff(inter):
    return max(inter.ts) + timedelta(seconds=1)


class RecommendService:
    def __init__(self, inter, ids, vecs, fused, meta, booster, titles=None, cutoff=None):
        # The base snapshot ends at the model's training cutoff; interactions
        # after it are not known to the API until they arrive as events.
        self.cutoff = cutoff or serving_cutoff(inter)
        self.snapshot = Snapshot(inter, self.cutoff)
        self.catalog = Catalog(ids, set(ids))
        self.vectors = (vecs.text, vecs.image, fused)
        self.items = ItemTable(self.catalog, meta)
        self.generators = {
            "popularity": PopularityGenerator("popularity", self.snapshot, self.catalog),
            "recent_pop": PopularityGenerator("recent_popularity", self.snapshot, self.catalog, recent=True),
            "cooc": CoocGenerator("cooc", self.snapshot, self.catalog),
            "content": ContentGenerator("content_fused_last5", fused, last_n=5),
        }
        self.booster = booster
        names = booster.feature_name()
        if names != FEATURES:  # training-serving skew guard
            raise ValueError(f"model features {names} do not match serving features {FEATURES}")
        self.titles = titles or {}

    def recommend(self, user, events=(), k=10, explain=True):
        seen = set(self.snapshot.history.get(user, []))
        new = []
        for item, ts in events:  # only products not already in the user's history
            if item not in seen and item in self.catalog.index:
                seen.add(item)
                new.append((item, ts))
        snap = UserOverlay(self.snapshot, user, new) if new else self.snapshot
        known = bool(snap.history.get(user))
        with stage("candidates"):
            cands = candidates(self.generators, snap, self.catalog, [user])
        with stage("features"):
            pairs, X = build_features(snap, self.catalog, self.vectors, self.items, [user], cands)
        if not pairs:
            fallback = self.generators["recent_pop"].recommend(snap, self.catalog, [user], k)[user]
            return known, [self._item(r, s, None) for r, s in fallback]
        with stage("rank"):
            scores = self.booster.predict(X, num_iteration=self.booster.best_iteration or None)
            order = np.argsort(-scores, kind="stable")[:k]
        with stage("explain"):
            contrib = self.booster.predict(X[order], pred_contrib=True,
                                           num_iteration=self.booster.best_iteration or None) if explain else None
        out = []
        for n, idx in enumerate(order):
            reasons = None
            if explain:
                c = contrib[n][:-1]  # last column is the bias
                top = np.argsort(-c)[:3]
                reasons = [{"feature": FEATURES[j], "value": _json_number(X[idx, j]),
                            "contribution": round(float(c[j]), 6)} for j in top if c[j] > 0]
            out.append(self._item(pairs[idx][1], float(scores[idx]), reasons))
        return known, out

    def _item(self, row, score, reasons):
        asin = self.catalog.ids[row]
        item = {"row": row, "parent_asin": asin, "score": score, "title": self.titles.get(asin, "")}
        if reasons is not None:
            item["reasons"] = reasons
        return item


def save_model(booster, cutoff, path=SERVING_MODEL):
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))
    path.with_suffix(".json").write_text(json.dumps(
        {"cutoff": cutoff.isoformat(), "features": FEATURES, "best_iteration": booster.best_iteration}, indent=2))


def load_model(path=SERVING_MODEL):
    """(booster, cutoff) for the served ranker."""
    import lightgbm as lgb
    from datetime import datetime

    booster = lgb.Booster(model_file=str(path))
    meta = json.loads(path.with_suffix(".json").read_text())
    booster.best_iteration = meta.get("best_iteration") or 0
    return booster, datetime.fromisoformat(meta["cutoff"])
