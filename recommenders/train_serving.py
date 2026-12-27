"""Train the ranker the API serves, evaluate it, register it and promote it.

    python -m recommenders.train_serving                     # cutoff = end of data
    python -m recommenders.train_serving --cutoff 2023-04-01 # leave the rest for replay

Same procedure as the experiment (recommenders/experiment.py): labels are
the 90 days before the cutoff, features come from the snapshot before
them. The API's base snapshot ends at the same cutoff, and interactions
after it can be replayed as live events (pipeline/simulator.py).

Writes data/models/lambdamart_serving.txt and a .json with the cutoff and
feature list, which the API checks against its own feature list at startup.

If there are interactions after the cutoff, the model is also evaluated on
the next 90 days (forward holdout) against recent popularity. With MLflow
installed the run is logged, the model is registered as `vitrin-ranker`,
and it becomes the `champion` only if it is not worse than the current
champion on the same window (recommenders/tracking.py). Without a forward
window there is nothing to compare, so promotion needs --force.
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

from recommenders import tracking
from recommenders.experiment import LABEL_DAYS, evaluate, generators, load_meta, log, rank_with, train_ranker
from recommenders.features import FEATURES, ItemTable
from recommenders.generators import Catalog, fill
from recommenders.interactions import Interactions, Snapshot
from recommenders.item_vectors import ItemVectors
from recommenders.serving import SERVING_MODEL, save_model, serving_cutoff

EVAL_DAYS = 90
K = 100


def forward_eval(inter, ids, vecs, fused, meta, booster, cutoff, days=EVAL_DAYS):
    """NDCG/recall of the model and of recent popularity on the `days` after
    the cutoff, from the snapshot at the cutoff. None if there is no data."""
    end = cutoff + timedelta(days=days)
    targets = inter.window(cutoff, end)
    if not targets:
        return None, None
    snap = Snapshot(inter, cutoff)
    catalog = Catalog(ids, inter.items_available(end))
    items = ItemTable(catalog, meta)
    users = sorted(targets)
    new_items = {i for t in targets.values() for i in t if snap.item_count.get(i, 0) == 0}
    gens = generators(snap, catalog, vecs, fused)
    fallback = gens["recent_pop"].recommend(snap, catalog, users, K)

    def named(recs):
        return {u: [catalog.ids[r] for r, _ in lst] for u, lst in recs.items()}

    report = {
        "recent_popularity": evaluate(named(fill(fallback, fallback, K)), targets, snap, new_items)[0],
        "lambdamart": evaluate(named(fill(rank_with(booster, snap, catalog, vecs, fused, items, gens, users, K),
                                          fallback, K)), targets, snap, new_items)[0],
    }
    window = f"{cutoff:%Y-%m-%d}+{days}d"
    return report, window


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cutoff", type=datetime.fromisoformat, help="default: end of the data")
    parser.add_argument("--force", action="store_true", help="make this version the champion regardless")
    parser.add_argument("--no-promote", action="store_true", help="register only")
    args = parser.parse_args()

    log("loading interactions, vectors and catalog data")
    inter = Interactions.load()
    ids = sorted(set(inter.items))
    vecs = ItemVectors.load(ids)
    fused = vecs.fused(0.5)
    meta = load_meta()
    cutoff = args.cutoff or serving_cutoff(inter)
    params = {"cutoff": f"{cutoff:%Y-%m-%d}", "label_days": LABEL_DAYS, "eval_days": EVAL_DAYS,
              "fusion_alpha": 0.5, "features": len(FEATURES)}

    with tracking.run("serving-ranker", run_name=f"cutoff {cutoff:%Y-%m-%d}", params=params):
        items = ItemTable(Catalog(ids, set(ids)), meta)
        booster = train_ranker(inter, ids, vecs, fused, items, cutoff)
        save_model(booster, cutoff)
        log(f"saved {SERVING_MODEL} (cutoff {cutoff:%Y-%m-%d})")
        tracking.log_metrics({"best_iteration": float(booster.best_iteration or 0)})

        report, window = forward_eval(inter, ids, vecs, fused, meta, booster, cutoff)
        metrics = {}
        if report:
            metrics = {k.replace("@", "_at_"): v for k, v in report["lambdamart"]["all"].items() if k != "users"}
            tracking.log_metrics(tracking.flatten_report(report))
            out = Path("results") / "serving_eval.json"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps({"window": window, "report": report}, indent=2))
            tracking.log_artifact(out)
            base = report["recent_popularity"]["all"]["ndcg@10"]
            log(f"forward eval {window}: lambdamart ndcg@10 {metrics['ndcg_at_10']:.4f} "
                f"vs recent popularity {base:.4f} ({report['lambdamart']['all']['users']} users)")
        else:
            log("no interactions after the cutoff: no forward evaluation")

        version = tracking.register_ranker(booster, cutoff, FEATURES, window, metrics)
        if version is None:
            log("MLflow not installed or VITRIN_MLFLOW=0: not registered")
            return
        log(f"registered {tracking.MODEL_NAME} v{version}")
        if args.no_promote:
            return
        if not report and not args.force:
            log("not promoted: no forward evaluation (use --force)")
            return
        promoted, reason = tracking.promote(version, force=args.force)
        log(f"{'promoted' if promoted else 'not promoted'} v{version} to @{tracking.ALIAS}: {reason}")


if __name__ == "__main__":
    main()
