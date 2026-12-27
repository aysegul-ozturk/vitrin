"""All search systems, built from whatever indexes exist.

    python -m search.systems list
    python -m search.systems query dense_full "zelda switch"

Systems (the step 5 ablation):
    bm25                keyword baseline (step 4)
    bm25_pop            bm25 re-ranked with Amazon rating counts
    dense_title         bge vectors of the title only
    dense_full          bge vectors of title + brand + features + description
    clip_image          CLIP: query text vs product photo
    fusion_title_image  dense_title + clip_image   (paper: "image + title")
    fusion_full_image   dense_full + clip_image
    hybrid              RRF of bm25 and dense_full

A system is skipped when its index is missing (e.g. before images are
downloaded), so evaluation works at every stage.
"""
import os
import sys


from search.bm25 import INDEX_DIR, BM25Search
from search.dense import FusionSearch, VectorSearch
from search.hybrid import HybridSearch, PopularityRerank

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
FUSION_ALPHA = 0.5  # fixed before evaluation; not tuned on the test queries
POPULARITY_BETA = 0.3
# Candidates per side for fusion and per system for hybrid. The step 5
# evaluation used 200 and 100; step 9 measures what lower values cost.
FUSION_DEPTH = int(os.environ.get("VITRIN_FUSION_DEPTH", "200"))
HYBRID_DEPTH = int(os.environ.get("VITRIN_HYBRID_DEPTH", "100"))


class _Lazy:
    """Load an encoder the first time a query needs it."""

    def __init__(self, factory):
        self.factory, self.obj = factory, None

    def __call__(self, query):
        if self.obj is None:
            self.obj = self.factory()
        return self.obj.encode_query(query)


def existing_tables(conn, schema="features"):
    rows = conn.execute(
        "select table_name from information_schema.tables where table_schema = %s", (schema,)
    ).fetchall()
    return {r[0] for r in rows}


def build_systems(dsn=DSN, text_encoder=None, clip_encoder=None, pool_size=10):
    from psycopg_pool import ConnectionPool

    conn = ConnectionPool(dsn, min_size=1, max_size=pool_size, open=True,
                          kwargs={"autocommit": True})
    with conn.connection() as c:
        catalog = c.execute(
            "select parent_asin, title, rating_number from marts.dim_products where title is not null"
        ).fetchall()
        tables = existing_tables(c)
    titles = {a: t for a, t, _ in catalog}
    ratings = {a: n for a, _, n in catalog if n}

    if text_encoder is None:
        from embed.encoders import TextEncoder

        text_encoder = _Lazy(TextEncoder)
    if clip_encoder is None:
        from embed.encoders import ClipEncoder

        clip_encoder = _Lazy(ClipEncoder)

    systems = {}
    if (INDEX_DIR / "products.json").exists():
        systems["bm25"] = BM25Search.load()
        systems["bm25_pop"] = PopularityRerank("bm25_pop", systems["bm25"], ratings, beta=POPULARITY_BETA)
    for table in ("text_title", "text_full"):
        if table in tables:
            name = "dense_" + table.split("_")[1]
            systems[name] = VectorSearch(name, table, text_encoder, titles, conn)
    if "image_clip" in tables:
        systems["clip_image"] = VectorSearch("clip_image", "image_clip", clip_encoder, titles, conn)
        for text_name, fused in (("dense_title", "fusion_title_image"), ("dense_full", "fusion_full_image")):
            if text_name in systems:
                systems[fused] = FusionSearch(fused, systems[text_name], systems["clip_image"], alpha=FUSION_ALPHA,
                                               depth=FUSION_DEPTH)
    if "bm25" in systems and "dense_full" in systems:
        systems["hybrid"] = HybridSearch("hybrid", [systems["bm25"], systems["dense_full"]], depth=HYBRID_DEPTH)
    for name, system in systems.items():
        system.name = name
    return systems


def main(argv):
    if argv[:1] == ["list"]:
        print("\n".join(build_systems()))
    elif len(argv) >= 3 and argv[0] == "query":
        systems = build_systems()
        if argv[1] not in systems:
            sys.exit(f"unknown or unavailable system {argv[1]!r}; available: {', '.join(systems)}")
        for rank, (pid, score, title) in enumerate(systems[argv[1]].search(" ".join(argv[2:]), k=10), 1):
            print(f"{rank:2d}. {score:6.3f}  {pid}  {title[:110]}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
