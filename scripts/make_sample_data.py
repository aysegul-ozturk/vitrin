"""Generate a small SYNTHETIC dataset in the Amazon Reviews 2023 format.

Used for tests and CI, where the real category files are not available.
It deliberately includes the messy cases the dbt layers must handle:
- the same (user, product) reviewed more than once at different times
- reviews whose product has no metadata (orphans)
- prices that are null, numbers, or non-numeric strings
- products with no images, or no image marked MAIN

Usage: python scripts/make_sample_data.py [out_dir] [category]
       (defaults: data/sample, Video_Games)
"""
import gzip
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

SEED = 7
N_PRODUCTS = 300
N_USERS = 500
N_REVIEWS = 4000
START = datetime(2019, 1, 1, tzinfo=timezone.utc)
END = datetime(2023, 9, 1, tzinfo=timezone.utc)


def product(i: int, rng: random.Random) -> dict:
    asin = f"P{i:05d}"
    images = []
    if rng.random() < 0.9:
        variant = "MAIN" if rng.random() < 0.8 else "PT01"
        images.append({
            "thumb": f"https://example.com/{asin}_thumb.jpg",
            "large": f"https://example.com/{asin}_large.jpg",
            "variant": variant,
            "hi_res": None if rng.random() < 0.3 else f"https://example.com/{asin}_hi.jpg",
        })
    price_roll = rng.random()
    price = None if price_roll < 0.8 else (round(rng.uniform(3, 80), 2) if price_roll < 0.95 else "—")
    return {
        "main_category": "Sample",
        "title": f"Sample product {i}",
        "average_rating": round(rng.uniform(2.5, 5.0), 1),
        "rating_number": rng.randint(1, 500),
        "features": [] if rng.random() < 0.85 else ["Gentle formula"],
        "description": [] if rng.random() < 0.83 else ["A sample description."],
        "price": price,
        "images": images,
        "videos": [],
        "store": f"Store {i % 40}",
        "categories": [],
        "details": {},
        "parent_asin": asin,
        "bought_together": None,
    }


def main(out_dir: str = "data/sample", category: str = "Video_Games") -> None:
    rng = random.Random(SEED)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    products = [product(i, rng) for i in range(N_PRODUCTS)]
    # Long-tailed popularity: a few products and users get most reviews.
    product_weights = [1 / (i + 1) ** 0.8 for i in range(N_PRODUCTS + 20)]  # +20 orphans
    user_weights = [1 / (i + 1) ** 1.1 for i in range(N_USERS)]
    span_ms = int((END - START).total_seconds() * 1000)
    start_ms = int(START.timestamp() * 1000)

    reviews = []
    for _ in range(N_REVIEWS):
        p = rng.choices(range(N_PRODUCTS + 20), product_weights)[0]
        u = rng.choices(range(N_USERS), user_weights)[0]
        reviews.append({
            "rating": float(rng.randint(1, 5)),
            "title": "ok",
            "text": "sample review",
            "images": [],
            "asin": f"P{p:05d}V",
            "parent_asin": f"P{p:05d}",  # P00300..P00319 have no metadata
            "user_id": f"U{u:05d}",
            "timestamp": start_ms + rng.randrange(span_ms),
            "helpful_vote": rng.randint(0, 3),
            "verified_purchase": rng.random() < 0.9,
        })

    with gzip.open(out / f"meta_{category}.jsonl.gz", "wt") as f:
        for p in products:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with gzip.open(out / f"{category}.jsonl.gz", "wt") as f:
        for r in reviews:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(products)} products and {len(reviews)} reviews to {out}/")


if __name__ == "__main__":
    main(*sys.argv[1:])
