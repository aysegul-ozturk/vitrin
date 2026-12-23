"""Compute item vectors and save them to data/embeddings/.

    python -m embed.build text_title     # bge on the title only
    python -m embed.build text_full      # bge on title + store + features + description
    python -m embed.build image_clip     # CLIP on the downloaded product image

Each run writes <name>.npy (float32, one L2-normalised row per product)
and <name>.ids.txt (the parent_asin of each row). Load them into Postgres
with `python -m embed.load <name>`.

text_title vs text_full mirrors the title-only vs richer-input comparison
in the IEEE BigData paper; image_clip adds the visual modality.
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psycopg

from embed.images import IMAGE_DIR, image_path

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
EMBED_DIR = Path(os.environ.get("VITRIN_EMBED_DIR", "data/embeddings"))
FULL_TEXT_CHARS = 2000  # the model reads ~256 tokens anyway
NAMES = ("text_title", "text_full", "image_clip")


def full_text(title, store, features, description):
    parts = [title, f"Brand: {store}" if store else None, features, description]
    return ". ".join(p for p in parts if p)[:FULL_TEXT_CHARS]


def catalog_texts(name, dsn=DSN):
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            "select parent_asin, title, store, features_text, description_text "
            "from marts.dim_products where title is not null order by parent_asin"
        ).fetchall()
    ids = [r[0] for r in rows]
    texts = [r[1] if name == "text_title" else full_text(*r[1:]) for r in rows]
    return ids, texts


def save(name, ids, vectors, out_dir=EMBED_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{name}.npy", np.asarray(vectors, dtype=np.float32))
    (out_dir / f"{name}.ids.txt").write_text("\n".join(ids) + "\n")


def load_saved(name, out_dir=EMBED_DIR):
    out_dir = Path(out_dir)
    ids = (out_dir / f"{name}.ids.txt").read_text().split()
    return ids, np.load(out_dir / f"{name}.npy")


def build_text(name):
    from embed.encoders import TextEncoder

    ids, texts = catalog_texts(name)
    print(f"{name}: encoding {len(ids)} products")
    vectors = TextEncoder().encode_docs(texts)
    save(name, ids, vectors)


def build_images(batch_size=128):
    from PIL import Image

    from embed.encoders import ClipEncoder

    ids = sorted(p.stem for p in Path(IMAGE_DIR).glob("*.jpg"))
    print(f"image_clip: encoding {len(ids)} images from {IMAGE_DIR}/")
    encoder = ClipEncoder()

    def open_image(asin):
        with Image.open(image_path(asin)) as img:
            return img.convert("RGB")

    out, start = [], time.time()
    with ThreadPoolExecutor(8) as pool:  # decode the next batch while the GPU works
        for i in range(0, len(ids), batch_size):
            images = list(pool.map(open_image, ids[i:i + batch_size]))
            out.append(encoder.encode_images(images))
            done = i + len(images)
            if (i // batch_size) % 50 == 0 or done == len(ids):
                print(f"  {done}/{len(ids)}  {done / (time.time() - start):.0f} img/s", flush=True)
    save("image_clip", ids, np.concatenate(out))


def main(argv):
    if len(argv) != 1 or argv[0] not in NAMES:
        print(__doc__)
        sys.exit(1)
    start = time.time()
    build_images() if argv[0] == "image_clip" else build_text(argv[0])
    print(f"saved {EMBED_DIR}/{argv[0]}.npy in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1:])
