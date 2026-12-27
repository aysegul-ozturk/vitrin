"""Candidates and ranking features, computed the same way for training and
serving (one code path, so there is no training-serving skew).

Every feature uses only the Snapshot (interactions before its cutoff) and
static catalog data. Catalog fields that are a 2023 crawl snapshot and so
contain the future (rating_number, average_rating) are deliberately not
used here.
"""
from collections import Counter

import numpy as np

from recommenders.generators import user_matrix

SOURCES = (("cooc", 100), ("content", 100), ("recent_pop", 50))
MISSING_RANK = 1000

FEATURES = [
    "sim_text_all", "sim_text_last5", "sim_image_last5", "sim_fused_last5",
    "rank_cooc", "score_cooc", "rank_content", "score_content", "rank_recent_pop",
    "log_pop_all", "log_pop_recent", "item_age_days", "item_days_since_last", "item_is_new",
    "log_user_history", "user_days_since_last", "user_platform_share",
    "price", "has_price", "has_image", "has_description",
]


def candidates(generators, snapshot, catalog, users):
    """user -> {row: {"rank_<src>": r, "score_<src>": s}}, union of all sources."""
    out = {u: {} for u in users}
    for name, k in SOURCES:
        recs = generators[name].recommend(snapshot, catalog, users, k)
        for u, pairs in recs.items():
            for rank, (row, score) in enumerate(pairs, start=1):
                out[u].setdefault(row, {})[f"rank_{name}"] = rank
                out[u][row][f"score_{name}"] = score
    return out


class ItemTable:
    """Per-catalog-row static data: platform (category_l2), price, flags."""

    def __init__(self, catalog, meta):
        n = len(catalog.ids)
        platforms = sorted({m["category_l2"] for m in meta.values() if m.get("category_l2")})
        self.platform_index = {p: k for k, p in enumerate(platforms)}
        self.platform = np.full(n, -1, dtype=np.int32)
        self.price = np.full(n, np.nan, dtype=np.float32)
        self.has_description = np.zeros(n, dtype=np.float32)
        for row, a in enumerate(catalog.ids):
            m = meta.get(a, {})
            if m.get("category_l2"):
                self.platform[row] = self.platform_index[m["category_l2"]]
            if m.get("price") is not None:
                self.price[row] = float(m["price"])
            self.has_description[row] = float(bool(m.get("has_description")))
        self._has_image = None

    def has_image(self, image_matrix):
        if self._has_image is None or len(self._has_image) != len(image_matrix):
            self._has_image = image_matrix.any(axis=1).astype(np.float32)
        return self._has_image


def snapshot_item_arrays(snapshot, catalog):
    """Item popularity, age and recency arrays, computed once per (snapshot,
    catalog) and cached: the API builds features for one user per request,
    and this loop over every item would otherwise dominate its latency.

    A UserOverlay adds one user's new events and may move the cutoff
    forward; item statistics always come from its base snapshot, measured
    at the base cutoff, so the result never depends on which request filled
    the cache first."""
    base = getattr(snapshot, "_base", snapshot)
    cache = base.__dict__.setdefault("_item_arrays", {})
    key = id(catalog)
    if key not in cache:
        cache[key] = _item_arrays(base, catalog)
    return cache[key]


def _item_arrays(snapshot, catalog):
    n = len(catalog.ids)
    pop = np.zeros(n, np.float32)
    recent = np.zeros(n, np.float32)
    age = np.full(n, np.nan, np.float32)
    since = np.full(n, np.nan, np.float32)
    for i, c in snapshot.item_count.items():
        r = catalog.index.get(i)
        if r is not None:
            pop[r] = np.log1p(c)
            recent[r] = np.log1p(snapshot.item_recent.get(i, 0))
            age[r] = snapshot.days_since(snapshot.item_first[i])
            since[r] = snapshot.days_since(snapshot.item_last[i])
    return pop, recent, age, since


def build_features(snapshot, catalog, vectors, items, users, cands, chunk=200_000):
    """Returns (pairs, X): pairs is a list of (user, row), X float32 [n_pairs, len(FEATURES)]."""
    users = list(users)
    text, image, fused = vectors
    U_text_all = user_matrix(snapshot, catalog, users, text)
    U_text_l5 = user_matrix(snapshot, catalog, users, text, last_n=5)
    U_img_l5 = user_matrix(snapshot, catalog, users, image, last_n=5)
    U_fus_l5 = user_matrix(snapshot, catalog, users, fused, last_n=5)

    hist_len = np.array([len(snapshot.history.get(u, [])) for u in users], np.float32)
    user_since = np.array([snapshot.days_since(snapshot.user_last.get(u)) for u in users], np.float32)
    n_platforms = max(1, len(items.platform_index))
    platform_counts = np.zeros((len(users), n_platforms), np.float32)
    for n, u in enumerate(users):
        for p, c in Counter(items.platform[r] for r in catalog.rows(snapshot.history.get(u, []))).items():
            if p >= 0:
                platform_counts[n, p] = c
    pop, recent, age, since = snapshot_item_arrays(snapshot, catalog)
    has_image = items.has_image(vectors[1])

    pairs, pu, pi, src = [], [], [], []
    for n, u in enumerate(users):
        for row, info in cands.get(u, {}).items():
            pairs.append((u, row))
            pu.append(n)
            pi.append(row)
            src.append(info)
    pu, pi = np.array(pu, np.int64), np.array(pi, np.int64)
    X = np.zeros((len(pairs), len(FEATURES)), np.float32)
    col = {f: k for k, f in enumerate(FEATURES)}

    for lo in range(0, len(pairs), chunk):
        a, b = pu[lo:lo + chunk], pi[lo:lo + chunk]
        X[lo:lo + chunk, col["sim_text_all"]] = np.einsum("ij,ij->i", U_text_all[a], text[b])
        X[lo:lo + chunk, col["sim_text_last5"]] = np.einsum("ij,ij->i", U_text_l5[a], text[b])
        X[lo:lo + chunk, col["sim_image_last5"]] = np.einsum("ij,ij->i", U_img_l5[a], image[b])
        X[lo:lo + chunk, col["sim_fused_last5"]] = np.einsum("ij,ij->i", U_fus_l5[a], fused[b])

    for name in ("cooc", "content", "recent_pop"):
        X[:, col[f"rank_{name}"]] = [s.get(f"rank_{name}", MISSING_RANK) for s in src]
    for name in ("cooc", "content"):
        X[:, col[f"score_{name}"]] = [s.get(f"score_{name}", 0.0) for s in src]

    X[:, col["log_pop_all"]] = pop[pi]
    X[:, col["log_pop_recent"]] = recent[pi]
    X[:, col["item_age_days"]] = age[pi]
    X[:, col["item_days_since_last"]] = since[pi]
    X[:, col["item_is_new"]] = (pop[pi] == 0).astype(np.float32)
    X[:, col["log_user_history"]] = np.log1p(hist_len[pu])
    X[:, col["user_days_since_last"]] = user_since[pu]
    plat = items.platform[pi]
    share = np.where(plat >= 0, platform_counts[pu, np.maximum(plat, 0)], 0) / np.maximum(hist_len[pu], 1)
    X[:, col["user_platform_share"]] = share
    X[:, col["price"]] = items.price[pi]
    X[:, col["has_price"]] = (~np.isnan(items.price[pi])).astype(np.float32)
    X[:, col["has_image"]] = has_image[pi]
    X[:, col["has_description"]] = items.has_description[pi]
    return pairs, X
