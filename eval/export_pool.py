"""Write the results to be labelled to a CSV, for labelling outside the terminal tool.

    python -m eval.export_pool               # top 10 per query
    python -m eval.export_pool --depth 20

Output: eval/search_pool.csv with query, rank, parent_asin, title, the
systems that returned the product, and the product's store and first
feature lines to help judge it. Results come from every available system
(pooling); products that already have a judgment are left out.
"""
import argparse
import csv
import os
from pathlib import Path

import psycopg

from eval.search_judgments import read_judgments, read_queries

POOL_FILE = Path("eval/search_pool.csv")
DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")


def product_details(asins):
    with psycopg.connect(DSN) as conn:
        rows = conn.execute(
            "select parent_asin, coalesce(store, ''), left(coalesce(features_text, ''), 300) "
            "from marts.dim_products where parent_asin = any(%s)",
            (list(asins),),
        ).fetchall()
    return {asin: (store, features) for asin, store, features in rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=10)
    args = parser.parse_args()

    from search.systems import build_systems

    judged = read_judgments()
    engines = list(build_systems().values())
    rows = []
    for query in read_queries():
        done = set(judged.get(query, {}))
        found = {}  # parent_asin -> row, in first-seen order
        for engine in engines:
            for pid, _, title in engine.search(query, k=args.depth):
                if pid in done:
                    continue
                if pid not in found:
                    found[pid] = {"query": query, "rank": len(found) + 1, "parent_asin": pid,
                                  "title": title, "found_by": []}
                found[pid]["found_by"].append(engine.name)
        for row in found.values():
            row["found_by"] = " ".join(row["found_by"])
            rows.append(row)

    details = product_details({r["parent_asin"] for r in rows})
    with POOL_FILE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query", "rank", "parent_asin", "title", "found_by", "store", "features"])
        writer.writeheader()
        for r in rows:
            store, features = details.get(r["parent_asin"], ("", ""))
            writer.writerow({**r, "store": store, "features": features})
    print(f"wrote {len(rows)} results for {len(read_queries())} queries -> {POOL_FILE}")


if __name__ == "__main__":
    main()
