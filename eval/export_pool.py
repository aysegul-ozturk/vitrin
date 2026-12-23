"""Write the results to be labelled to a CSV, for labelling outside the terminal tool.

    python -m eval.export_pool               # top 10 per query
    python -m eval.export_pool --depth 20

Output: eval/search_pool.csv with query, rank, parent_asin, title, and the
product's store and first feature lines to help judge it. Products that
already have a judgment are left out.
"""
import argparse
import csv
import os
from pathlib import Path

import psycopg

from eval.search_judgments import read_judgments, read_queries
from search.bm25 import BM25Search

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

    judged = read_judgments()
    engines = [BM25Search.load()]
    rows = []
    for query in read_queries():
        seen = set(judged.get(query, {}))
        rank = 0
        for engine in engines:
            for pid, _, title in engine.search(query, k=args.depth):
                if pid in seen:
                    continue
                seen.add(pid)
                rank += 1
                rows.append({"query": query, "rank": rank, "parent_asin": pid, "title": title})

    details = product_details({r["parent_asin"] for r in rows})
    with POOL_FILE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query", "rank", "parent_asin", "title", "store", "features"])
        writer.writeheader()
        for r in rows:
            store, features = details.get(r["parent_asin"], ("", ""))
            writer.writerow({**r, "store": store, "features": features})
    print(f"wrote {len(rows)} results for {len(read_queries())} queries -> {POOL_FILE}")


if __name__ == "__main__":
    main()
