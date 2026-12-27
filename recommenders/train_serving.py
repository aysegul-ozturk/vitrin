"""Train the ranker the API serves.

    python -m recommenders.train_serving

Same procedure as the experiment (recommenders/experiment.py), with the
cutoff at the end of the data: labels are the last 90 days, features come
from the snapshot before them. Writes data/models/lambdamart_serving.txt
and a .json with the cutoff and feature list, which the API checks
against its own feature list at startup.
"""
from recommenders.experiment import load_meta, log, train_ranker
from recommenders.features import ItemTable
from recommenders.generators import Catalog
from recommenders.interactions import Interactions
from recommenders.item_vectors import ItemVectors
from recommenders.serving import SERVING_MODEL, save_model, serving_cutoff


def main():
    log("loading interactions, vectors and catalog data")
    inter = Interactions.load()
    ids = sorted(set(inter.items))
    vecs = ItemVectors.load(ids)
    fused = vecs.fused(0.5)
    cutoff = serving_cutoff(inter)
    items = ItemTable(Catalog(ids, set(ids)), load_meta())
    booster = train_ranker(inter, ids, vecs, fused, items, cutoff)
    save_model(booster, cutoff)
    log(f"saved {SERVING_MODEL} (cutoff {cutoff:%Y-%m-%d})")


if __name__ == "__main__":
    main()
