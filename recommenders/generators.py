"""Candidate generators. All work on item row numbers of one catalog and on
a Snapshot, and return for each user an ordered list of (row, score).

    PopularityGenerator   most interacted items (all time or last 90 days)
    ContentGenerator      user vector = mean of history item vectors (all or
                          last n), nearest items by dot product (exact
                          search here; the API in step 7 uses the HNSW index)
    CoocGenerator         item-item co-occurrence: items bought by the same
                          users as the user's recent items (cosine-normalised)

Items already in the user's history and items not available yet (first
interaction after the evaluated period) are never returned.
"""
import numpy as np
import scipy.sparse as sp

from recommenders.item_vectors import normalise


class Catalog:
    def __init__(self, ids, available):
        self.ids = list(ids)
        self.index = {a: r for r, a in enumerate(self.ids)}
        self.allowed = np.array([a in available for a in self.ids], dtype=bool)

    def rows(self, items):
        return [self.index[i] for i in items if i in self.index]


def _top_rows(scores, k, banned_rows):
    scores = scores.copy()
    if banned_rows:
        scores[list(banned_rows)] = -np.inf
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top], kind="stable")]
    return [(int(r), float(scores[r])) for r in top if np.isfinite(scores[r])]


class PopularityGenerator:
    def __init__(self, name, snapshot, catalog, recent=False):
        self.name = name
        counts = snapshot.item_recent if recent else snapshot.item_count
        rows = [(catalog.index[i], c) for i, c in counts.items() if i in catalog.index]
        rows = [(r, c) for r, c in rows if catalog.allowed[r]]
        rows.sort(key=lambda rc: (-rc[1], catalog.ids[rc[0]]))
        self.ranked = [(r, float(np.log1p(c))) for r, c in rows]

    def recommend(self, snapshot, catalog, users, k):
        out = {}
        for u in users:
            seen = set(catalog.rows(snapshot.history.get(u, [])))
            out[u] = [(r, s) for r, s in self.ranked[: k + len(seen)] if r not in seen][:k]
        return out


def user_matrix(snapshot, catalog, users, matrix, last_n=None):
    U = np.zeros((len(users), matrix.shape[1]), dtype=np.float32)
    for n, u in enumerate(users):
        rows = catalog.rows(snapshot.history.get(u, []))
        if last_n:
            rows = rows[-last_n:]
        if rows:
            U[n] = matrix[rows].mean(axis=0)
    return normalise(U)


class ContentGenerator:
    def __init__(self, name, matrix, last_n=None, block=512):
        self.name, self.matrix, self.last_n, self.block = name, matrix, last_n, block

    def recommend(self, snapshot, catalog, users, k):
        users = list(users)
        U = user_matrix(snapshot, catalog, users, self.matrix, self.last_n)
        out = {}
        for start in range(0, len(users), self.block):
            chunk = users[start:start + self.block]
            S = U[start:start + self.block] @ self.matrix.T
            S[:, ~catalog.allowed] = -np.inf
            for n, u in enumerate(chunk):
                if not U[start + n].any():
                    out[u] = []  # no history: nothing to base a user vector on
                    continue
                out[u] = _top_rows(S[n], k, set(catalog.rows(snapshot.history.get(u, []))))
        return out


class CoocGenerator:
    def __init__(self, name, snapshot, catalog, neighbours=100, max_user_items=100, last_n=20):
        self.name, self.last_n = name, last_n
        n_items = len(catalog.ids)
        rows, cols = [], []
        for n, items in enumerate(snapshot.history.values()):
            item_rows = sorted(set(catalog.rows(items[-max_user_items:])))
            rows += [n] * len(item_rows)
            cols += item_rows
        X = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                          shape=(len(snapshot.history), n_items))
        C = (X.T @ X).tocsr()
        C.setdiag(0)
        C.eliminate_zeros()
        deg = np.asarray(X.sum(axis=0)).ravel()
        inv = np.divide(1.0, np.sqrt(deg), out=np.zeros_like(deg), where=deg > 0)
        C = sp.diags(inv) @ C @ sp.diags(inv)
        self.sim = self._keep_top(C.tocsr(), neighbours)

    @staticmethod
    def _keep_top(C, k):
        data, indices, indptr = [], [], [0]
        for r in range(C.shape[0]):
            lo, hi = C.indptr[r], C.indptr[r + 1]
            vals, cols = C.data[lo:hi], C.indices[lo:hi]
            if len(vals) > k:
                keep = np.argpartition(-vals, k - 1)[:k]
                vals, cols = vals[keep], cols[keep]
            data.append(vals)
            indices.append(cols)
            indptr.append(indptr[-1] + len(vals))
        return sp.csr_matrix((np.concatenate(data) if data else [], np.concatenate(indices) if indices else [],
                              indptr), shape=C.shape)

    def scores(self, snapshot, catalog, users):
        rows, cols = [], []
        for n, u in enumerate(users):
            item_rows = catalog.rows(snapshot.history.get(u, [])[-self.last_n:])
            rows += [n] * len(item_rows)
            cols += item_rows
        H = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                          shape=(len(users), len(catalog.ids)))
        return (H @ self.sim).tocsr()

    def recommend(self, snapshot, catalog, users, k):
        users = list(users)
        S = self.scores(snapshot, catalog, users)
        out = {}
        for n, u in enumerate(users):
            lo, hi = S.indptr[n], S.indptr[n + 1]
            cols, vals = S.indices[lo:hi], S.data[lo:hi]
            seen = set(catalog.rows(snapshot.history.get(u, [])))
            pairs = [(int(c), float(v)) for c, v in zip(cols, vals) if catalog.allowed[c] and c not in seen]
            pairs.sort(key=lambda p: -p[1])
            out[u] = pairs[:k]
        return out


def fill(recs, fallback, k):
    """Top up short lists (e.g. users without history) with a fallback list."""
    out = {}
    for u, pairs in recs.items():
        have = {r for r, _ in pairs}
        extra = [(r, s) for r, s in fallback.get(u, []) if r not in have]
        out[u] = (pairs + extra)[:k]
    return out
