"""Check a random sample of the search judgments by hand.

    python -m eval.audit_labels            # 50 random judgments
    python -m eval.audit_labels --n 30
    python -m eval.audit_labels --pool     # only pairs in eval/search_pool.csv

The judgments in eval/search_judgments.csv were produced with an LLM. This
tool shows a random sample WITHOUT the existing grade, asks for your own
grade, saves answers to eval/search_audit.csv and reports how often you
agree. Run it again to add more answers; already audited pairs are skipped.
"""
import argparse
import csv
import random
from pathlib import Path

from eval.search_judgments import JUDGMENTS_FILE

AUDIT_FILE = Path("eval/search_audit.csv")
FIELDS = ["query", "parent_asin", "llm_grade", "human_grade"]


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def agreement(audit_rows):
    """Exact agreement and agreement on relevant (grade >= 1) vs not."""
    n = len(audit_rows)
    if n == 0:
        return {"n": 0}
    exact = sum(r["llm_grade"] == r["human_grade"] for r in audit_rows)
    binary = sum((int(r["llm_grade"]) >= 1) == (int(r["human_grade"]) >= 1) for r in audit_rows)
    return {"n": n, "exact": exact / n, "relevant_vs_not": binary / n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--pool", action="store_true",
                        help="sample only judgments of the latest pool (eval/search_pool.csv), "
                             "i.e. the newest labelling round")
    args = parser.parse_args()

    done = {(r["query"], r["parent_asin"]) for r in read_rows(AUDIT_FILE)}
    candidates = [r for r in read_rows(JUDGMENTS_FILE) if (r["query"], r["parent_asin"]) not in done]
    if args.pool:
        latest = {(r["query"], r["parent_asin"]) for r in read_rows("eval/search_pool.csv")}
        candidates = [r for r in candidates if (r["query"], r["parent_asin"]) in latest]
    random.Random(args.seed).shuffle(candidates)

    new_file = not AUDIT_FILE.exists()
    with AUDIT_FILE.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, row in enumerate(candidates[: args.n], start=1):
            print(f"\n[{i}/{min(args.n, len(candidates))}] query: {row['query']}")
            while True:
                answer = input(f"  {row['title'][:110]}\n  grade 2/1/0, q=quit: ").strip().lower()
                if answer in {"0", "1", "2", "q"}:
                    break
            if answer == "q":
                break
            writer.writerow({"query": row["query"], "parent_asin": row["parent_asin"],
                             "llm_grade": row["grade"], "human_grade": answer})
            f.flush()

    stats = agreement(read_rows(AUDIT_FILE))
    if stats["n"]:
        print(f"\naudited {stats['n']}: exact agreement {stats['exact']:.0%}, "
              f"relevant-vs-not agreement {stats['relevant_vs_not']:.0%}")


if __name__ == "__main__":
    main()
