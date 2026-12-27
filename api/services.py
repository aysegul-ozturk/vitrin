"""Everything the API needs, loaded once at startup."""
import os
from dataclasses import dataclass

import psycopg

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
# dense_full, not fusion_full_image (best NDCG@10 in step 5): under load the
# image side cost p95 970 ms vs 150 ms, for an NDCG@10 gain (+0.031) that
# was not significant (p = 0.29). See docs/observability.md.
DEFAULT_SEARCH_SYSTEM = os.environ.get("VITRIN_SEARCH_SYSTEM", "dense_full")


@dataclass
class Services:
    search_systems: dict
    default_search: str
    products: dict          # parent_asin -> {"title", "image_url", "price"}
    recommender: object     # RecommendService
    events: object          # EventStore

    def search(self, query, k, system=None):
        name = system or self.default_search
        results = self.search_systems[name].search(query, k=k)
        return name, [self.product(pid, score) for pid, score, _ in results]

    def product(self, pid, score):
        p = self.products.get(pid, {})
        return {"parent_asin": pid, "score": round(float(score), 6), "title": p.get("title"),
                "image_url": p.get("image_url"), "price": p.get("price")}


def load_products(dsn=DSN):
    with psycopg.connect(dsn) as conn:
        rows = conn.execute("select parent_asin, title, image_url_large, price from marts.dim_products").fetchall()
    return {a: {"title": t, "image_url": u, "price": float(p) if p is not None else None} for a, t, u, p in rows}


def build_services(dsn=DSN):
    from pipeline.store import EventStore
    from recommenders.experiment import load_meta
    from recommenders.interactions import Interactions
    from recommenders.item_vectors import ItemVectors
    from recommenders.serving import RecommendService, load_model
    from search.systems import build_systems

    systems = build_systems(dsn)
    products = load_products(dsn)
    inter = Interactions.load(dsn)
    ids = sorted(set(inter.items))
    vecs = ItemVectors.load(ids)
    booster, cutoff = load_model()
    recommender = RecommendService(inter, ids, vecs, vecs.fused(0.5), load_meta(dsn), booster,
                                   titles={a: p["title"] for a, p in products.items()}, cutoff=cutoff)
    default = DEFAULT_SEARCH_SYSTEM if DEFAULT_SEARCH_SYSTEM in systems else next(iter(systems))
    services = Services(systems, default, products, recommender, EventStore(dsn))
    if os.environ.get("VITRIN_WARMUP", "1") != "0":
        warm_up(services)
    return services


def warm_up(services):
    """Load the encoders and fill the feature caches before the first request.

    Without this the first search loads bge and CLIP (~13 s) and the first
    recommendation computes the item statistics; both belong in startup.
    VITRIN_WARMUP=0 skips it (e.g. on a machine without the encoders).
    """
    for name in (services.default_search, "fusion_full_image"):
        if name in services.search_systems:  # fusion loads both the text and the image encoder
            services.search_systems[name].search("warm up", k=1)
    services.recommender.recommend("__warm_up__", k=1)
