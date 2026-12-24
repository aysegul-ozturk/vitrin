"""The ranking features must not see the future: adding interactions at or
after a snapshot's cutoff must not change anything computed from it."""
from datetime import datetime, timedelta

import numpy as np

from recommenders.features import ItemTable, build_features, candidates
from recommenders.generators import Catalog, ContentGenerator, CoocGenerator, PopularityGenerator, fill
from recommenders.interactions import Interactions, Snapshot
from recommenders.item_vectors import normalise

T0 = datetime(2022, 1, 1)
CUTOFF = T0 + timedelta(days=100)
ITEMS = [f"i{n}" for n in range(8)]


def day(n):
    return T0 + timedelta(days=n)


PAST = [
    ("u1", "i0", day(1)), ("u1", "i1", day(2)), ("u1", "i2", day(95)),
    ("u2", "i0", day(3)), ("u2", "i1", day(4)), ("u2", "i3", day(50)),
    ("u3", "i4", day(10)), ("u3", "i5", day(20)), ("u3", "i0", day(98)),
]
FUTURE = [  # at or after the cutoff, including a brand-new item and user
    ("u1", "i3", CUTOFF), ("u1", "i6", day(120)), ("u4", "i7", day(130)), ("u2", "i5", day(101)),
]


def setup(rows):
    inter = Interactions.from_rows(rows)
    snap = Snapshot(inter, CUTOFF)
    catalog = Catalog(ITEMS, set(ITEMS))
    rng = np.random.default_rng(0)
    text = normalise(rng.normal(size=(len(ITEMS), 6)).astype(np.float32))
    image = normalise(rng.normal(size=(len(ITEMS), 4)).astype(np.float32))
    fused = normalise(np.hstack([text, image]))
    meta = {i: {"category_l2": "PS4" if n % 2 else "Switch", "price": 10.0 * n, "has_description": n % 3 == 0}
            for n, i in enumerate(ITEMS)}
    gens = {
        "popularity": PopularityGenerator("popularity", snap, catalog),
        "recent_pop": PopularityGenerator("recent", snap, catalog, recent=True),
        "cooc": CoocGenerator("cooc", snap, catalog),
        "content": ContentGenerator("content", fused, last_n=5),
    }
    return inter, snap, catalog, (text, image, fused), ItemTable(catalog, meta), gens


def test_snapshot_ignores_future_interactions():
    _, a, *_ = setup(PAST)
    _, b, *_ = setup(PAST + FUTURE)
    assert a.history == b.history
    assert a.item_count == b.item_count and a.item_recent == b.item_recent
    assert a.item_first == b.item_first and a.user_last == b.user_last
    assert "u4" not in b.history and "i7" not in b.item_count


def test_features_identical_with_future_data():
    users = ["u1", "u2", "u3", "u4"]
    results = []
    for rows in (PAST, PAST + FUTURE):
        _, snap, catalog, vectors, items, gens = setup(rows)
        cands = candidates(gens, snap, catalog, users)
        results.append(build_features(snap, catalog, vectors, items, users, cands))
    (pairs_a, X_a), (pairs_b, X_b) = results
    assert pairs_a == pairs_b
    np.testing.assert_array_equal(X_a, X_b)


def test_labels_come_after_the_cutoff():
    inter, snap, *_ = setup(PAST + FUTURE)
    labels = inter.window(CUTOFF, day(200))
    assert labels["u1"] == {"i3", "i6"}
    assert all(t >= CUTOFF for u, i, t in zip(inter.users, inter.items, inter.ts) if i in labels.get(u, ()))
    assert "i7" not in inter.items_available(day(130)) and "i7" in inter.items_available(day(131))


def test_generators_exclude_seen_items_and_cooc_finds_co_bought():
    _, snap, catalog, vectors, _, gens = setup(PAST)
    for name in ("popularity", "recent_pop", "cooc", "content"):
        recs = gens[name].recommend(snap, catalog, ["u1"], 5)["u1"]
        assert not {catalog.ids[r] for r, _ in recs} & set(snap.history["u1"])
    # u2 bought i0, i1, i3; u1 bought i0, i1 -> i3 is co-bought with u1's items
    cooc = gens["cooc"].recommend(snap, catalog, ["u1"], 3)["u1"]
    assert catalog.ids[cooc[0][0]] == "i3"
    # no history: content and cooc return nothing; fill tops up from a fallback
    assert gens["content"].recommend(snap, catalog, ["u9"], 3)["u9"] == []
    fallback = gens["recent_pop"].recommend(snap, catalog, ["u9"], 3)
    assert len(fill({"u9": []}, fallback, 3)["u9"]) == 3
