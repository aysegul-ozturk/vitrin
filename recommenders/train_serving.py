"""Train the ranker the API serves.

    python -m recommenders.train_serving                     # cutoff = end of data
    python -m recommenders.train_serving --cutoff 2023-04-01 # leave the rest for replay

Same procedure as the experiment (recommenders/experiment.py): labels are
the 90 days before the cutoff, features come from the snapshot before
them. The API's base snapshot ends at the same cutoff, and interactions
after it can be replayed as live events (pipeline/simulator.py). Writes data/models/lambdamart_serving.txt
and a .json with the cutoff and feature list, which the API checks
against its own feature list at startup.
"""
import argparse
from datetime import datetime

from recommenders.experiment import load_meta, log, train_ranker
from recommenders.features import ItemTable
from recommenders.generators import Catalog
from recommenders.interactions import Interactions
from recommenders.item_vectors import ItemVectors
from recommenders.serving import SERVING_MODEL, save_model, serving_cutoff


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cutoff", type=datetime.fromisoformat, help="default: end of the data")
    args = parser.parse_args()
    log("loading interactions, vectors and catalog data")
    inter = Interactions.load()
    ids = sorted(set(inter.items))
    vecs = ItemVectors.load(ids)
    fused = vecs.fused(0.5)
    cutoff = args.cutoff or serving_cutoff(inter)
    items = ItemTable(Catalog(ids, set(ids)), load_meta())
    booster = train_ranker(inter, ids, vecs, fused, items, cutoff)
    save_model(booster, cutoff)
    log(f"saved {SERVING_MODEL} (cutoff {cutoff:%Y-%m-%d})")


if __name__ == "__main__":
    main()
