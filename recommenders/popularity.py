"""Popularity baseline: recommend the most interacted-with items (train
split only), skipping items the user has already interacted with.

Every learned model must beat this. It is also the fallback for users with
no history (cold start).
"""
from typing import Sequence


class PopularityRecommender:
    name = "popularity"

    def __init__(self, items_by_popularity: Sequence[str]):
        # Most popular first, e.g. from marts.item_popularity_train.
        self.items = list(items_by_popularity)

    def recommend(self, seen: set[str], k: int) -> list[str]:
        recs = []
        for item in self.items:
            if item not in seen:
                recs.append(item)
                if len(recs) == k:
                    break
        return recs
