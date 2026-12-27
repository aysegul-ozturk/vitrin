"""Latency and approximation measurements for the latency budget (step 9).

    python -m search.benchmark ann        # HNSW ef_search vs recall and latency
    python -m search.benchmark systems    # per search system: p50/p95 and time per stage

ann: for each vector table, random catalog items are used as queries; the
exact neighbours come from a numpy dot product over all vectors, the
approximate ones from pgvector's HNSW index at several ef_search values.
Recall@k = share of the exact top k that the index returns.

systems: every available search system runs the labelled queries
(eval/search_queries.txt) a few times; the report gives end-to-end p50/p95
and the mean time per stage (encode, ann, rescore, bm25).

Results go to results/benchmark_ann.md and results/benchmark_search.md.
"""
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import psycopg

from embed.build import load_saved
from search.dense import to_pgvector

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
EF_FOR_K10 = (10, 20, 40, 80, 160, 320)
EF_FOR_K100 = (100, 200, 400)


def percentile(values, p):
    return float(np.percentile(values, p)) if values else float("nan")


def exact_top(vectors, query_rows, k):
    out = []
    for r in query_rows:
        sims = vectors @ vectors[r]
        sims[r] = -np.inf  # the query item itself
        top = np.argpartition(-sims, k)[:k]
        out.append(set(top.tolist()))
    return out


def ann_top(conn, table, ids, vectors, query_rows, k, ef, schema="features"):
    index = {a: n for n, a in enumerate(ids)}
    results, times = [], []
    for r in query_rows:
        vec = to_pgvector(vectors[r])
        start = time.perf_counter()
        with conn.transaction():
            conn.execute("select set_config('hnsw.ef_search', %s, true)", (str(ef),))
            rows = conn.execute(f"select parent_asin from {schema}.{table} order by embedding <=> %s::vector "
                                "limit %s", (vec, k + 1)).fetchall()
        times.append(time.perf_counter() - start)
        found = [index[a] for (a,) in rows if index.get(a) != r][:k]
        results.append(set(found))
    return results, times


def recall(exact, approx, k):
    return statistics.fmean(len(e & a) / k for e, a in zip(exact, approx))


def run_ann(tables=("text_full", "image_clip"), n_queries=200, seed=0, schema="features", dsn=DSN):
    lines = ["## HNSW ef_search vs recall (pgvector, m = 16, ef_construction = 64)", ""]
    rng = np.random.default_rng(seed)
    with psycopg.connect(dsn, autocommit=True) as conn:
        for table in tables:
            ids, vectors = load_saved(table)
            query_rows = rng.choice(len(ids), size=min(n_queries, len(ids)), replace=False).tolist()
            ann_top(conn, table, ids, vectors, query_rows, 100, max(EF_FOR_K100), schema)  # warm the cache
            lines += [f"### {table} ({len(ids)} vectors, {len(query_rows)} queries)", "",
                      "| k | ef_search | recall@k | p50 ms | p95 ms |", "|---|---|---|---|---|"]
            for k, efs in ((10, EF_FOR_K10), (100, EF_FOR_K100)):
                exact = exact_top(vectors, query_rows, k)
                for ef in efs:
                    approx, times = ann_top(conn, table, ids, vectors, query_rows, k, ef, schema)
                    lines.append(f"| {k} | {ef} | {recall(exact, approx, k):.3f} | "
                                 f"{1000 * percentile(times, 50):.1f} | {1000 * percentile(times, 95):.1f} |")
                    print(lines[-1], flush=True)
            lines.append("")
    return "\n".join(lines) + "\n"


def run_systems(rounds=3):
    from eval.search_judgments import read_queries
    from search.systems import build_systems
    from search.timing import collect

    systems = build_systems()
    queries = read_queries()
    for system in systems.values():  # load encoders before timing
        system.search("warm up", k=10)
    lines = [f"## Search latency per system ({len(queries)} queries x {rounds} rounds, k = 10)", "",
             "| system | p50 ms | p95 ms | mean ms per stage |", "|---|---|---|---|"]
    for name, system in systems.items():
        totals, stages = [], {}
        for _ in range(rounds):
            for q in queries:
                start = time.perf_counter()
                with collect() as timings:
                    system.search(q, k=10)
                totals.append(time.perf_counter() - start)
                for s, t in timings.items():
                    stages.setdefault(s, []).append(t)
        breakdown = ", ".join(f"{s} {1000 * statistics.fmean(v):.1f}" for s, v in sorted(stages.items()))
        lines.append(f"| {name} | {1000 * percentile(totals, 50):.1f} | {1000 * percentile(totals, 95):.1f} | "
                     f"{breakdown} |")
        print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


def main(argv):
    if argv[:1] == ["ann"]:
        md, out = run_ann(), "results/benchmark_ann.md"
    elif argv[:1] == ["systems"]:
        md, out = run_systems(), "results/benchmark_search.md"
    else:
        print(__doc__)
        return
    Path("results").mkdir(exist_ok=True)
    Path(out).write_text(md)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
