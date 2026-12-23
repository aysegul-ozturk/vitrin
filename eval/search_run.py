"""Evaluate search systems against the hand-made judgments.

    python -m eval.search_run
    python -m eval.search_run --systems bm25 dense_full

Metrics per query, averaged over queries that have at least one grade 1+:
    NDCG@10   graded (exact = 3, partial = 1)
    Recall@50 share of the products graded 1+ that appear in the top 50
    MRR@10    1 / rank of the first exact (grade 2) match
    Judged@10 share of the top 10 that has a grade at all. Unjudged results
              count as not relevant, so a low value means the scores for
              that system are pessimistic; label more with eval.label_search.
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from eval.metrics import graded_ndcg_at_k, recall_at_k, reciprocal_rank
from eval.search_judgments import read_judgments, read_query_types

METRICS = ("ndcg@10", "recall@50", "mrr@10", "judged@10")


def evaluate_search(engine, judgments):
    per_query = {}
    for query, grades in judgments.items():
        relevant = {p for p, g in grades.items() if g >= 1}
        if not relevant:
            continue
        exact = {p for p, g in grades.items() if g == 2}
        ranked = [pid for pid, _, _ in engine.search(query, k=50)]
        per_query[query] = {
            "ndcg@10": graded_ndcg_at_k(ranked, grades, 10),
            "recall@50": recall_at_k(ranked, relevant, 50),
            "mrr@10": reciprocal_rank(ranked, exact, 10) if exact else 0.0,
            "judged@10": sum(p in grades for p in ranked[:10]) / max(1, min(10, len(ranked))),
        }
    summary = {"queries": len(per_query)}
    for metric in METRICS:
        summary[metric] = statistics.fmean(q[metric] for q in per_query.values()) if per_query else 0.0
    return summary, per_query


def by_type(per_query, types):
    """Mean NDCG@10 per query type."""
    groups = defaultdict(list)
    for query, scores in per_query.items():
        groups[types.get(query, "other")].append(scores["ndcg@10"])
    return {t: (statistics.fmean(v), len(v)) for t, v in groups.items()}


def to_markdown(report, types_order):
    lines = ["| system | queries | ndcg@10 | recall@50 | mrr@10 | judged@10 |", "|---|---|---|---|---|---|"]
    for name, r in report.items():
        s = r["summary"]
        lines.append(f"| {name} | {s['queries']} | {s['ndcg@10']:.4f} | {s['recall@50']:.4f} | "
                     f"{s['mrr@10']:.4f} | {s['judged@10']:.2f} |")
    md = "## Search on hand-labelled queries\n\n" + "\n".join(lines) + "\n"
    if len(report) > 1 or types_order:
        header = "| system | " + " | ".join(f"{t} ({report[next(iter(report))]['by_type'].get(t, (0, 0))[1]})"
                                           for t in types_order) + " |"
        lines = [header, "|---|" + "---|" * len(types_order)]
        for name, r in report.items():
            cells = [f"{r['by_type'][t][0]:.3f}" if t in r["by_type"] else "-" for t in types_order]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        md += "\n### NDCG@10 by query type (number of queries)\n\n" + "\n".join(lines) + "\n"
    return md


def main():
    from search.systems import build_systems

    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", nargs="*", help="default: every available system")
    args = parser.parse_args()

    judgments = read_judgments()
    if not judgments:
        print("No judgments yet: write queries in eval/search_queries.txt and run `make label`.")
        return
    types = read_query_types()
    types_order = list(dict.fromkeys(types.values()))
    systems = build_systems()
    names = args.systems or list(systems)
    report = {}
    for name in names:
        summary, per_query = evaluate_search(systems[name], judgments)
        report[name] = {"summary": summary, "by_type": by_type(per_query, types), "per_query": per_query}
    md = to_markdown(report, types_order)
    print(md)
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "search.md").write_text(md)
    (out / "search.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
