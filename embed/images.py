"""Download one product image per catalog item, resized for CLIP.

    python -m embed.images                 # all products with an image
    python -m embed.images --workers 32

Saves data/images/<parent_asin>.jpg with the longest side at most 256px
(CLIP looks at 224px, so nothing useful is lost and the folder stays
around 1-2 GB). Safe to stop and rerun: images already on disk are
skipped, and failures are listed in data/images/_failed.txt and skipped
too unless --retry-failed is given.
"""
import argparse
import io
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import psycopg
from PIL import Image

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
IMAGE_DIR = Path(os.environ.get("VITRIN_IMAGE_DIR", "data/images"))
MAX_SIDE = 256
MIN_SIDE = 50  # smaller images are placeholders or broken


def image_path(parent_asin, image_dir=IMAGE_DIR):
    return Path(image_dir) / f"{parent_asin}.jpg"


def catalog_images(dsn=DSN):
    with psycopg.connect(dsn) as conn:
        return conn.execute(
            "select parent_asin, image_url_large from marts.dim_products "
            "where image_url_large is not null order by parent_asin"
        ).fetchall()


def resize_and_save(data, path):
    img = Image.open(io.BytesIO(data))
    if min(img.size) < MIN_SIDE:
        raise ValueError(f"image too small: {img.size}")
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    tmp = path.with_suffix(".part")
    img.save(tmp, "JPEG", quality=90)
    tmp.rename(path)  # never leave a half-written .jpg behind


def fetch(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (vitrin research project)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_one(parent_asin, url, image_dir=IMAGE_DIR, retries=2):
    path = image_path(parent_asin, image_dir)
    for attempt in range(retries + 1):
        try:
            resize_and_save(fetch(url), path)
            return parent_asin, None
        except Exception as exc:  # network errors, bad images
            if attempt == retries:
                return parent_asin, f"{type(exc).__name__}: {exc}"
            time.sleep(1 + attempt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    failed_file = IMAGE_DIR / "_failed.txt"
    failed = set()
    if failed_file.exists() and not args.retry_failed:
        failed = {line.split("\t")[0] for line in failed_file.read_text().splitlines()}

    todo = [(a, u) for a, u in catalog_images() if not image_path(a).exists() and a not in failed]
    print(f"{len(todo)} images to download ({len(failed)} known failures skipped)")
    start, done, errors = time.time(), 0, 0
    with ThreadPoolExecutor(args.workers) as pool, failed_file.open("a") as flog:
        futures = [pool.submit(download_one, a, u) for a, u in todo]
        for fut in as_completed(futures):
            asin, err = fut.result()
            done += 1
            if err:
                errors += 1
                flog.write(f"{asin}\t{err}\n")
                flog.flush()
            if done % 2000 == 0 or done == len(todo):
                rate = done / (time.time() - start)
                left = (len(todo) - done) / rate / 60 if rate else 0
                print(f"  {done}/{len(todo)}  {errors} failed  {rate:.0f}/s  ~{left:.0f} min left", flush=True)
    print("done")


if __name__ == "__main__":
    main()
