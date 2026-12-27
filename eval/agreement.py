"""How far the LLM relevance labels can be trusted: agreement with a human.

    python -m eval.agreement        # table to stdout and results/label_agreement.md

Compares `llm_grade` with `human_grade` in eval/search_audit.csv (grades
0/1/2, the human did not see the LLM grade). Reports, per audit round:

- exact agreement and relevant-vs-not agreement (grade >= 1);
- Cohen's kappa: agreement corrected for chance, given how often each
  rater uses each grade. Unweighted treats 1-vs-2 like 0-vs-2;
- quadratic-weighted kappa: a 0-vs-2 disagreement costs four times a
  one-step one, the usual choice for ordinal grades;
- binary kappa on relevant (>= 1) vs not;
- 95% intervals from a bootstrap that resamples queries, not pairs: pairs
  of one query share the query's difficulty, so resampling pairs would make
  the intervals too narrow.

Round 1 audited the first labels (and the rules were revised after it, so
its agreement is optimistic); round 2 audited labels the human had not
seen. Later rounds append with their number.
"""
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

AUDIT_FILE = Path("eval/search_audit.csv")
GRADES = (0, 1, 2)


def cohen_kappa(a, b, weights=None, categories=GRADES):
    """Cohen's kappa for two raters. weights: None, "linear" or "quadratic"."""
    n = len(a)
    if n == 0:
        return float("nan")
    k = len(categories)
    index = {c: i for i, c in enumerate(categories)}
    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observed[index[x]][index[y]] += 1 / n
    row = [sum(r) for r in observed]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]

    def w(i, j):  # disagreement weight
        if weights is None:
            return 0.0 if i == j else 1.0
        d = abs(i - j) / (k - 1)
        return d if weights == "linear" else d * d

    obs = sum(w(i, j) * observed[i][j] for i in range(k) for j in range(k))
    exp = sum(w(i, j) * row[i] * col[j] for i in range(k) for j in range(k))
    return 1.0 - obs / exp if exp > 0 else float("nan")


def stats(pairs):
    """pairs: list of (llm, human) ints."""
    a, b = [p[0] for p in pairs], [p[1] for p in pairs]
    binary_a, binary_b = [int(x >= 1) for x in a], [int(y >= 1) for y in b]
    n = len(pairs)
    return {
        "n": n,
        "exact": sum(x == y for x, y in pairs) / n if n else float("nan"),
        "relevant_vs_not": sum(x == y for x, y in zip(binary_a, binary_b)) / n if n else float("nan"),
        "kappa": cohen_kappa(a, b),
        "kappa_quadratic": cohen_kappa(a, b, "quadratic"),
        "kappa_binary": cohen_kappa(binary_a, binary_b, categories=(0, 1)),
    }


def bootstrap(rows, metric, trials=2000, seed=0):
    """95% interval for `metric`, resampling whole queries."""
    by_query = defaultdict(list)
    for r in rows:
        by_query[r["query"]].append((int(r["llm_grade"]), int(r["human_grade"])))
    queries = sorted(by_query)
    rng = random.Random(seed)
    values = []
    for _ in range(trials):
        sample = [p for q in rng.choices(queries, k=len(queries)) for p in by_query[q]]
        value = stats(sample)[metric]
        if value == value:
            values.append(value)
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def read_audit(path=AUDIT_FILE):
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r.setdefault("round", "")
        r["round"] = r["round"] or "1"
    return rows


def confusion(rows):
    c = Counter((int(r["llm_grade"]), int(r["human_grade"])) for r in rows)
    lines = ["| LLM \\ human | 0 | 1 | 2 |", "|---|---|---|---|"]
    for x in GRADES:
        lines.append(f"| {x} | " + " | ".join(str(c[(x, y)]) for y in GRADES) + " |")
    return "\n".join(lines)


def report(rows):
    rounds = sorted({r["round"] for r in rows}, key=int)
    groups = [(f"round {k}", [r for r in rows if r["round"] == k]) for k in rounds]
    if len(rounds) > 1:
        groups.append(("all", rows))
    out = ["| audit | pairs | queries | exact | relevant vs not | kappa | quadratic kappa | binary kappa |",
           "|---|---|---|---|---|---|---|---|"]
    for name, part in groups:
        s = stats([(int(r["llm_grade"]), int(r["human_grade"])) for r in part])
        lo, hi = bootstrap(part, "kappa_quadratic")
        out.append(f"| {name} | {s['n']} | {len({r['query'] for r in part})} | {s['exact']:.0%} | "
                   f"{s['relevant_vs_not']:.0%} | {s['kappa']:.2f} | {s['kappa_quadratic']:.2f} "
                   f"[{lo:.2f}, {hi:.2f}] | {s['kappa_binary']:.2f} |")
    out += ["", "Quadratic kappa with a 95% query-bootstrap interval.", "",
            "Confusion matrix, all rounds (rows: LLM grade, columns: human grade):", "", confusion(rows)]
    return "\n".join(out)


def main():
    md = "# LLM label agreement with the human audit\n\n" + report(read_audit()) + "\n"
    print(md)
    out = Path("results") / "label_agreement.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(md)


if __name__ == "__main__":
    main()
