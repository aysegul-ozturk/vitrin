"""Step 6 recommendation experiment: candidate generators, LambdaMART, ablation.

    python -m recommenders.experiment --split val
    python -m recommenders.experiment --split test        # once, at the end
    python -m recommenders.experiment --split val --max-users 3000   # quick run

Steps, all point-in-time:
1. Ranker training data: Snapshot at (cutoff - 90 days); labels are the
   interactions in the 90 days up to the cutoff. Users whose candidates
   contain no label are dropped (they carry no ranking signal).
2. LambdaMART (LightGBM lambdarank) on FEATURES, early-stopped on 10% of
   the training users (never on the evaluated split).
3. Evaluation: Snapshot at the split's start, targets in the split, every
   generator and the ranker scored with the same metrics, overall and for
   cold users, warm users by history length (mirrors the paper's
   history-length analysis) and for new items (first seen in the split).

Writes results/recommend_<split>.md and .json and data/models/lambdamart_<split>.txt.
"""
import argparse
import json
import random
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import psycopg

from eval.metrics import hit_rate_at_k, ndcg_at_k, recall_at_k
from recommenders import tracking
from recommenders.features import FEATURES, ItemTable, build_features, candidates
from recommenders.generators import Catalog, ContentGenerator, CoocGenerator, PopularityGenerator, fill
from recommenders.interactions import DSN, Interactions, Snapshot, split_dates
from recommenders.item_vectors import ItemVectors

LABEL_DAYS = 90
KS = (10, 50, 100)
FAR_FUTURE_DAYS = 10_000
HISTORY_BUCKETS = ((1, 1), (2, 4), (5, 20), (21, 10**9))
# (baseline, candidate): each answers one question
COMPARISONS = [
    ("popularity", "recent_popularity"),          # does recency matter for popularity?
    ("recent_popularity", "cooc"),                 # collaborative signal vs popularity
    ("content_text_all", "content_text_last5"),    # paper: last 5 items vs whole history
    ("content_text_last5", "content_fused_last5"), # does the image help? (warm users)
    ("cooc", "lambdamart"),                        # does learning to rank beat co-occurrence?
    # Added after the validation run showed recent popularity, not cooc, to be
    # the strongest single generator; fixed before the test split is run.
    ("recent_popularity", "lambdamart"),
]


def log(msg, start=[time.time()]):
    print(f"[{time.time() - start[0]:6.0f}s] {msg}", flush=True)


def load_meta(dsn=DSN):
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            "select parent_asin, category_l2, price, has_description from marts.dim_products where in_interactions"
        ).fetchall()
    return {a: {"category_l2": c, "price": p, "has_description": d} for a, c, p, d in rows}


def generators(snapshot, catalog, vecs, fused):
    return {
        "popularity": PopularityGenerator("popularity", snapshot, catalog),
        "recent_pop": PopularityGenerator("recent_popularity", snapshot, catalog, recent=True),
        "cooc": CoocGenerator("cooc", snapshot, catalog),
        "content": ContentGenerator("content_fused_last5", fused, last_n=5),
    }


def labels_for(pairs, catalog, targets):
    return np.array([1 if catalog.ids[row] in targets.get(u, ()) else 0 for u, row in pairs], np.float32)


def group_sizes(pairs):
    sizes, last = [], object()
    for u, _ in pairs:
        if u != last:
            sizes.append(0)
            last = u
        sizes[-1] += 1
    return sizes


def train_ranker(inter, ids, vecs, fused, items, cutoff, max_users=None, seed=7):
    import lightgbm as lgb

    train_cutoff = cutoff - timedelta(days=LABEL_DAYS)
    snap = Snapshot(inter, train_cutoff)
    catalog = Catalog(ids, inter.items_available(cutoff))
    labels = inter.window(train_cutoff, cutoff)
    users = sorted(labels)
    if max_users and len(users) > max_users:
        users = sorted(random.Random(seed).sample(users, max_users))
    log(f"ranker training: snapshot at {train_cutoff:%Y-%m-%d}, {len(users)} label users")
    gens = generators(snap, catalog, vecs, fused)
    cands = {}
    for lo in range(0, len(users), 4000):  # chunked: candidate dicts for all users would be large
        part = candidates(gens, snap, catalog, users[lo:lo + 4000])
        cands.update({u: c for u, c in part.items() if any(catalog.ids[r] in labels[u] for r in c)})
    users = [u for u in users if u in cands]
    log(f"  {len(users)} users have a label among their candidates")
    pairs, X = build_features(snap, catalog, (vecs.text, vecs.image, fused), items, users, cands)
    y = labels_for(pairs, catalog, labels)
    log(f"  {len(pairs)} training rows, {int(y.sum())} positives")

    rng = random.Random(seed)
    held = set(rng.sample(users, max(1, len(users) // 10)))
    tr = np.array([u not in held for u, _ in pairs])
    pairs_tr = [p for p, keep in zip(pairs, tr) if keep]
    pairs_ho = [p for p, keep in zip(pairs, tr) if not keep]
    params = {
        "objective": "lambdarank", "metric": "ndcg", "eval_at": [10], "learning_rate": 0.05,
        "num_leaves": 31, "min_data_in_leaf": 100, "bagging_fraction": 0.8, "bagging_freq": 1,
        "feature_fraction": 0.8, "seed": seed, "verbose": -1,
    }
    dtrain = lgb.Dataset(X[tr], y[tr], group=group_sizes(pairs_tr), feature_name=FEATURES)
    dvalid = lgb.Dataset(X[~tr], y[~tr], group=group_sizes(pairs_ho), reference=dtrain)
    booster = lgb.train(params, dtrain, num_boost_round=500, valid_sets=[dvalid],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
    log(f"  trained, best iteration {booster.best_iteration}")
    return booster


def rank_with(model, snap, catalog, vecs, fused, items, gens, users, k, chunk=4000):
    out = {}
    for lo in range(0, len(users), chunk):
        part = users[lo:lo + chunk]
        cands = candidates(gens, snap, catalog, part)
        pairs, X = build_features(snap, catalog, (vecs.text, vecs.image, fused), items, part, cands)
        scores = model.predict(X, num_iteration=model.best_iteration) if len(pairs) else []
        per_user = {u: [] for u in part}
        for (u, row), s in zip(pairs, scores):
            per_user[u].append((row, float(s)))
        for u, lst in per_user.items():
            out[u] = sorted(lst, key=lambda p: -p[1])[:k]
    return out


def paired_test(a, b, trials=10000, seed=0):
    d = np.asarray(b, np.float64) - np.asarray(a, np.float64)
    if len(d) == 0:
        return 0.0, 1.0
    obs, rng, extreme = d.mean(), np.random.default_rng(seed), 0
    for start in range(0, trials, 200):
        n = min(200, trials - start)
        signs = rng.integers(0, 2, size=(n, len(d)), dtype=np.int8) * 2 - 1
        extreme += int((np.abs((signs * d).mean(axis=1)) >= abs(obs) - 1e-12).sum())
    return float(obs), (extreme + 1) / (trials + 1)


def evaluate(recs, targets, snap, new_items, ks=KS):
    users = sorted(targets)
    hist = {u: len(snap.history.get(u, [])) for u in users}
    groups = {"all": users, "cold": [u for u in users if hist[u] == 0]}
    groups["warm"] = [u for u in users if hist[u] > 0]
    for lo, hi in HISTORY_BUCKETS:
        label = f"warm {lo}" if lo == hi else (f"warm {lo}+" if hi > 10**6 else f"warm {lo}-{hi}")
        groups[label] = [u for u in users if lo <= hist[u] <= hi]
    result, per_user = {}, {}
    for u in users:
        r = recs.get(u, [])
        per_user[u] = {f"ndcg@{k}": ndcg_at_k(r, targets[u], k) for k in ks}
        per_user[u].update({f"recall@{k}": recall_at_k(r, targets[u], k) for k in ks})
        per_user[u].update({f"hit@{k}": hit_rate_at_k(r, targets[u], k) for k in ks})
    for g, members in groups.items():
        row = {"users": len(members)}
        for m in per_user[users[0]] if users else []:
            row[m] = float(np.mean([per_user[u][m] for u in members])) if members else float("nan")
        result[g] = row
    new_users = [u for u in users if targets[u] & new_items]
    result["new items"] = {
        "users": len(new_users),
        "recall@100": float(np.mean([len(set(recs.get(u, [])[:100]) & targets[u] & new_items)
                                     / len(targets[u] & new_items) for u in new_users])) if new_users else float("nan"),
    }
    return result, per_user


def to_markdown(split, report, sig, importances, ks=KS):
    groups = ["all", "warm", "cold", "warm 1", "warm 2-4", "warm 5-20", "warm 21+"]
    first = next(iter(report.values()))
    lines = [f"## Recommendation on {split}", "",
             "| model | " + " | ".join(f"recall@{k}" for k in ks) + " | ndcg@10 | hit@10 | new-item recall@100 |",
             "|---|" + "---|" * (len(ks) + 3)]
    for name, r in report.items():
        a = r["all"]
        lines.append(f"| {name} | " + " | ".join(f"{a[f'recall@{k}']:.4f}" for k in ks)
                     + f" | {a['ndcg@10']:.4f} | {a['hit@10']:.4f} | {r['new items']['recall@100']:.4f} |")
    lines += ["", "### NDCG@10 by user group (users)", "",
              "| model | " + " | ".join(f"{g} ({first[g]['users']})" for g in groups) + " |",
              "|---|" + "---|" * len(groups)]
    for name, r in report.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[g]['ndcg@10']:.4f}" for g in groups) + " |")
    if sig:
        lines += ["", "### Paired randomization test, NDCG@10 per user (10,000 trials)", "",
                  "| baseline | candidate | users | difference | p-value |", "|---|---|---|---|---|"]
        lines += [f"| {a} | {b} | {n} | {d:+.5f} | {p:.4f} |" for a, b, n, d, p in sig]
    if importances:
        lines += ["", "### LambdaMART feature importance (gain, share)", "", "| feature | share |", "|---|---|"]
        lines += [f"| {f} | {v:.3f} |" for f, v in importances]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--max-users", type=int, help="evaluate a random sample of users (quick runs)")
    parser.add_argument("--max-train-users", type=int, default=None)
    parser.add_argument("--skip-ranker", action="store_true")
    args = parser.parse_args()

    val_start, test_start = split_dates()
    cutoff = val_start if args.split == "val" else test_start
    end = test_start if args.split == "val" else test_start + timedelta(days=FAR_FUTURE_DAYS)

    log("loading interactions, vectors and catalog data")
    inter = Interactions.load()
    ids = sorted(set(inter.items))
    vecs = ItemVectors.load(ids)
    fused = vecs.fused(0.5)
    items_meta = load_meta()

    model = None
    if not args.skip_ranker:
        catalog_tr = Catalog(ids, inter.items_available(cutoff))
        model = train_ranker(inter, ids, vecs, fused, ItemTable(catalog_tr, items_meta), cutoff,
                             max_users=args.max_train_users)

    snap = Snapshot(inter, cutoff)
    catalog = Catalog(ids, inter.items_available(end))
    items = ItemTable(catalog, items_meta)
    targets = inter.window(cutoff, end)
    users = sorted(targets)
    if args.max_users and len(users) > args.max_users:
        users = sorted(random.Random(0).sample(users, args.max_users))
        targets = {u: targets[u] for u in users}
    new_items = {i for t in targets.values() for i in t if snap.item_count.get(i, 0) == 0}
    log(f"evaluating {len(users)} users on {args.split} (snapshot {cutoff:%Y-%m-%d}), "
        f"{len(new_items)} target items are new")

    gens = generators(snap, catalog, vecs, fused)
    k = max(KS)
    fallback = gens["recent_pop"].recommend(snap, catalog, users, k)
    models = {
        "popularity": gens["popularity"],
        "recent_popularity": gens["recent_pop"],
        "cooc": gens["cooc"],
        "content_text_all": ContentGenerator("content_text_all", vecs.text),
        "content_text_last5": ContentGenerator("content_text_last5", vecs.text, last_n=5),
        "content_image_last5": ContentGenerator("content_image_last5", vecs.image, last_n=5),
        "content_fused_last5": gens["content"],
        "content_fused_all": ContentGenerator("content_fused_all", fused),
    }
    report, per_user = {}, {}
    for name, gen in models.items():
        recs = fill(gen.recommend(snap, catalog, users, k), fallback, k)
        recs = {u: [catalog.ids[r] for r, _ in lst] for u, lst in recs.items()}
        report[name], per_user[name] = evaluate(recs, targets, snap, new_items)
        log(f"  {name}: ndcg@10 {report[name]['all']['ndcg@10']:.4f}")

    importances = []
    if model is not None:
        ranked = fill(rank_with(model, snap, catalog, vecs, fused, items, gens, users, k), fallback, k)
        recs = {u: [catalog.ids[r] for r, _ in lst] for u, lst in ranked.items()}
        report["lambdamart"], per_user["lambdamart"] = evaluate(recs, targets, snap, new_items)
        log(f"  lambdamart: ndcg@10 {report['lambdamart']['all']['ndcg@10']:.4f}")
        gain = model.feature_importance(importance_type="gain")
        total = gain.sum() or 1.0
        importances = sorted(zip(FEATURES, gain / total), key=lambda fv: -fv[1])
        Path("data/models").mkdir(parents=True, exist_ok=True)
        model.save_model(f"data/models/lambdamart_{args.split}.txt")

    sig = []
    for a, b in COMPARISONS:
        if a in per_user and b in per_user:
            pool = users
            if "last5" in b:  # content comparisons are about users with history
                pool = [u for u in users if snap.history.get(u)]
            d, p = paired_test([per_user[a][u]["ndcg@10"] for u in pool], [per_user[b][u]["ndcg@10"] for u in pool])
            sig.append((a, b, len(pool), d, p))

    md = to_markdown(args.split, report, sig, importances)
    print(md)
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / f"recommend_{args.split}.md").write_text(md)
    (out / f"recommend_{args.split}.json").write_text(json.dumps(
        {"split": args.split, "report": report, "significance": sig,
         "importances": [(f, float(v)) for f, v in importances]}, indent=2))
    params = {"split": args.split, "snapshot": f"{cutoff:%Y-%m-%d}", "users": len(users),
              "max_train_users": args.max_train_users, "ranker": model is not None}
    with tracking.run("recommendation-experiments", run_name=args.split, params=params):
        tracking.log_metrics(tracking.flatten_report(report))
        for path in (out / f"recommend_{args.split}.md", out / f"recommend_{args.split}.json"):
            tracking.log_artifact(path)
    log("done")


if __name__ == "__main__":
    main()
