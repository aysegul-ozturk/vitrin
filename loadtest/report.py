"""Compare a Locust run with the latency budget.

    python -m loadtest.report results/load_stats.csv

Budget: p95 under 150 ms for /recommend and /search (the target set in the
project plan), 50 ms for /events, and no failed requests.
"""
import csv
import sys
from pathlib import Path

BUDGET_MS = {"/recommend": 150, "/search": 150, "/search?system=bm25": 150, "/events": 50}


def report(path):
    rows = [r for r in csv.DictReader(open(path)) if r["Name"] in BUDGET_MS]
    lines = ["| endpoint | requests | failures | rps | p50 ms | p95 ms | p99 ms | budget p95 | within |",
             "|---|---|---|---|---|---|---|---|---|"]
    ok_all = True
    for r in rows:
        p95 = float(r["95%"])
        ok = p95 <= BUDGET_MS[r["Name"]] and int(r["Failure Count"]) == 0
        ok_all &= ok
        lines.append(f"| {r['Name']} | {r['Request Count']} | {r['Failure Count']} | {float(r['Requests/s']):.1f} | "
                     f"{float(r['50%']):.0f} | {p95:.0f} | {float(r['99%']):.0f} | {BUDGET_MS[r['Name']]} | "
                     f"{'yes' if ok else 'no'} |")
    return "\n".join(lines) + "\n", ok_all


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/load_stats.csv"
    md, ok = report(path)
    print(md)
    Path(path).with_name("load_report.md").write_text(md)
    print("all endpoints within budget" if ok else "some endpoints are over budget")


if __name__ == "__main__":
    main()
