"""Label search results by hand, one query at a time.

    python -m eval.label_search            # top 20 per query
    python -m eval.label_search --depth 30

For each query in eval/search_queries.txt it shows the top results that
are not judged yet and asks for a grade:
    2 = exactly what the query asks for
    1 = related / partly matching
    0 = not relevant
    s = skip the rest of this query,  q = quit (progress is saved after every answer)

Results come from every search system available ("pooling"), so later
systems get judged on the same products. Run it again after adding a
system: only new, unjudged products are shown.
"""
import argparse

from eval.search_judgments import append_judgment, read_judgments, read_queries


def systems():
    from search.systems import build_systems

    return list(build_systems().values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=20)
    args = parser.parse_args()

    queries = read_queries()
    judged = read_judgments()
    engines = systems()

    for qi, query in enumerate(queries, start=1):
        done = judged.get(query, {})
        pool, seen = [], set(done)
        for engine in engines:
            for pid, _, title in engine.search(query, k=args.depth):
                if pid not in seen:
                    pool.append((pid, title))
                    seen.add(pid)
        if not pool:
            continue
        print(f"\n[{qi}/{len(queries)}] {query}   ({len(done)} judged, {len(pool)} to go)")
        for pid, title in pool:
            while True:
                answer = input(f"  {title[:100]}\n  [{pid}] grade 2/1/0, s=skip, q=quit: ").strip().lower()
                if answer in {"0", "1", "2", "s", "q"}:
                    break
            if answer == "q":
                return
            if answer == "s":
                break
            append_judgment(query, pid, int(answer), title)


if __name__ == "__main__":
    main()
