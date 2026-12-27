"""Evaluate search systems against the hand-made judgments.

    python -m eval.search_run
    python -m eval.search_run --systems bm25 dense_full
    python -m eval.search_run --set holdout          # the confirmatory set only
    python -m eval.search_run --grades lenient       # label sensitivity (see below)

Metrics per query, averaged over queries that have at least one grade 1+:
    NDCG@10   graded (exact = 3, partial = 1)
    Recall@50 share of the products graded 1+ that appear in the top 50
    MRR@10    1 / rank of the first exact (grade 2) match
    Judged@10 share of the top 10 that has a grade at all. Unjudged results
              count as not relevant, so a low value means the scores for
              that system are pessimistic; label more with eval.label_search.

--set dev|holdout|all picks queries by the '# === set:' headers in the
queries file. --grades remaps the labels to check that conclusions do not
hinge on the LLM's main disagreement with the human audit (the LLM grades
1 where the human grades 2, eval.agreement):
    as-labelled  0/1/2 as judged
    lenient      every 1 counts as 2 (closer to the human's grading)
    strict       every 1 counts as 0: only exact matches count
"""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from eval.metrics import graded_ndcg_at_k, recall_at_k, reciprocal_rank
from eval.search_judgments import read_judgments, read_query_sets, read_query_types

METRICS = ("ndcg@10", "recall@50", "mrr@10", "judged@10")

# (baseline, candidate) pairs tested for significance; each answers one question
COMPARISONS = [
    ("bm25", "bm25_pop"),                   # does popularity help keyword search?
    ("bm25", "dense_full"),                 # dense vs keyword
    ("dense_title", "dense_full"),          # does richer text help?
    ("dense_title", "fusion_title_image"),  # does the image help? (paper: title vs image+title)
    ("dense_full", "fusion_full_image"),    # does the image help on top of full text?
    ("dense_full", "hybrid"),               # does adding BM25 help dense?
]


def paired_randomization_test(a, b, trials=10000, seed=0):
    """Two-sided p-value for mean(b - a) over paired per-query scores.

    Under the null hypothesis the two systems are exchangeable, so each
    query's pair of scores is swapped with probability 1/2. The p-value is
    the share of random swaps whose mean difference is at least as large
    in absolute value as the observed one (Smucker et al., CIKM 2007).
    """
    import random

    diffs = [y - x for x, y in zip(a, b)]
    if not diffs:
        return 0.0, 1.0
    observed = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(trials):
        total = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(total / len(diffs)) >= abs(observed) - 1e-12:
            extreme += 1
    return observed, (extreme + 1) / (trials + 1)


def significance(report, metric="ndcg@10"):
    rows = []
    for base, cand in COMPARISONS:
        if base in report and cand in report:
            qa, qb = report[base]["per_query"], report[cand]["per_query"]
            queries = sorted(set(qa) & set(qb))
            diff, p = paired_randomization_test([qa[q][metric] for q in queries], [qb[q][metric] for q in queries])
            rows.append((base, cand, diff, p))
    return rows


GRADE_MAPS = {
    "as-labelled": {0: 0, 1: 1, 2: 2},
    "lenient": {0: 0, 1: 2, 2: 2},
    "strict": {0: 0, 1: 0, 2: 2},
}


def select(judgments, sets, query_set="all", grades="as-labelled"):
    """Judgments restricted to one query set, with grades remapped."""
    mapping = GRADE_MAPS[grades]
    return {q: {p: mapping[g] for p, g in pairs.items()} for q, pairs in judgments.items()
            if query_set == "all" or sets.get(q, "dev") == query_set}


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
    parser.add_argument("--set", dest="query_set", default="all", choices=["all", "dev", "holdout"])
    parser.add_argument("--grades", default="as-labelled", choices=list(GRADE_MAPS))
    args = parser.parse_args()

    judgments = select(read_judgments(), read_query_sets(), args.query_set, args.grades)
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
    md = f"Query set: {args.query_set}, grades: {args.grades}\n\n" + to_markdown(report, types_order)
    sig = significance(report)
    if sig:
        alpha = 0.05 / len(sig)
        md += ("\n### Paired randomization test, NDCG@10 (10,000 trials)\n\n"
               f"Bonferroni over {len(sig)} comparisons: significant if p < {alpha:.4f}.\n\n"
               "| baseline | candidate | difference | p-value | significant |\n|---|---|---|---|---|\n")
        md += "".join(f"| {a} | {b} | {d:+.4f} | {p:.4f} | {'yes' if p < alpha else 'no'} |\n"
                      for a, b, d, p in sig)
    print(md)
    out = Path("results")
    out.mkdir(exist_ok=True)
    suffix = "" if (args.query_set, args.grades) == ("all", "as-labelled") else f"_{args.query_set}_{args.grades}"
    (out / f"search{suffix}.md").write_text(md)
    (out / f"search{suffix}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
