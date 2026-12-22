"""Evaluate a recommender on the val or test split.

    python -m eval.run --model popularity --split val

Prints a results table and writes it to results/<model>_<split>.md and .json.
Metrics are averaged over users who have at least one interaction in the
split, and reported for all users, warm users (some earlier history) and
cold users (none).
"""
import argparse
import json
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path

from eval.data import load
from eval.metrics import catalog_coverage, hit_rate_at_k, ndcg_at_k, recall_at_k
from recommenders.popularity import PopularityRecommender

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
KS = (10, 50, 100)


def build_model(name, data):
    if name == "popularity":
        return PopularityRecommender(data.popular_items)
    raise ValueError(f"unknown model: {name}")


def evaluate(model, data, ks=KS):
    max_k = max(ks)
    recs = {u: model.recommend(data.history.get(u, set()), max_k) for u in data.targets}
    groups = {
        "all": list(data.targets),
        "warm": [u for u in data.targets if u in data.warm_users],
        "cold": [u for u in data.targets if u not in data.warm_users],
    }
    results = {}
    for group, users in groups.items():
        row = {"users": len(users)}
        for k in ks:
            if users:
                row[f"recall@{k}"] = statistics.fmean(recall_at_k(recs[u], data.targets[u], k) for u in users)
                row[f"ndcg@{k}"] = statistics.fmean(ndcg_at_k(recs[u], data.targets[u], k) for u in users)
                row[f"hit@{k}"] = statistics.fmean(hit_rate_at_k(recs[u], data.targets[u], k) for u in users)
        results[group] = row
    results["coverage"] = {f"coverage@{k}": catalog_coverage(recs.values(), k, data.catalog_size) for k in ks}
    return results


def to_markdown(model_name, split, results, ks=KS):
    cols = [f"{m}@{k}" for k in ks for m in ("recall", "ndcg", "hit")]
    lines = [
        f"## {model_name} on {split}",
        "",
        "| users | n | " + " | ".join(cols) + " |",
        "|---|---|" + "---|" * len(cols),
    ]
    for group in ("all", "warm", "cold"):
        row = results[group]
        vals = " | ".join(f"{row[c]:.4f}" if c in row else "—" for c in cols)
        lines.append(f"| {group} | {row['users']} | {vals} |")
    cov = ", ".join(f"{k}: {v:.4f}" for k, v in results["coverage"].items())
    lines += ["", f"Catalog coverage ({cov})"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="popularity")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    data = load(DSN, args.split)
    model = build_model(args.model, data)
    results = evaluate(model, data)

    md = to_markdown(args.model, args.split, results)
    print(md)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / f"{args.model}_{args.split}.md").write_text(md)
    (out / f"{args.model}_{args.split}.json").write_text(json.dumps(
        {"model": args.model, "split": args.split,
         "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "results": results}, indent=2))


if __name__ == "__main__":
    main()
