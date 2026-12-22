"""Evaluate search systems against the hand-made judgments.

    python -m eval.search_run

Metrics per query, averaged over queries that have at least one grade 1+:
    NDCG@10   graded (exact = 3, partial = 1)
    Recall@50 share of the products graded 1+ that appear in the top 50
    MRR@10    1 / rank of the first exact (grade 2) match
    Judged@10 share of the top 10 that has a grade at all. Unjudged results
              count as not relevant, so a low value means the scores for
              that system are pessimistic; label more with eval.label_search.
"""
import json
import statistics
from pathlib import Path

from eval.metrics import graded_ndcg_at_k, recall_at_k, reciprocal_rank
from eval.search_judgments import read_judgments
from search.bm25 import BM25Search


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
    for metric in ("ndcg@10", "recall@50", "mrr@10", "judged@10"):
        summary[metric] = statistics.fmean(q[metric] for q in per_query.values()) if per_query else 0.0
    return summary, per_query


def main():
    judgments = read_judgments()
    if not judgments:
        print("No judgments yet: write queries in eval/search_queries.txt and run `make label`.")
        return
    engines = [BM25Search.load()]
    lines = ["| system | queries | ndcg@10 | recall@50 | mrr@10 | judged@10 |", "|---|---|---|---|---|---|"]
    report = {}
    for engine in engines:
        summary, per_query = evaluate_search(engine, judgments)
        report[engine.name] = {"summary": summary, "per_query": per_query}
        lines.append(
            f"| {engine.name} | {summary['queries']} | {summary['ndcg@10']:.4f} | "
            f"{summary['recall@50']:.4f} | {summary['mrr@10']:.4f} | {summary['judged@10']:.2f} |"
        )
    md = "## Search on hand-labelled queries\n\n" + "\n".join(lines) + "\n"
    print(md)
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "search.md").write_text(md)
    (out / "search.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
