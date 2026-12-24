"""Combining search systems.

HybridSearch merges ranked lists with Reciprocal Rank Fusion: each system
gives a product 1 / (k + rank) and the scores are summed. RRF uses only
ranks, so BM25 scores and cosine similarities never have to be put on
the same scale. k = 60 is the value from the original RRF paper.

PopularityRerank re-scores a system's top results with how many ratings
the product has on Amazon (rating_number in the metadata):

    score = (1 - beta) * base_score + beta * log(1 + ratings) / log(1 + max_ratings)

with the base score rescaled to [0, 1] within the candidates. It targets
the BM25 failure seen in step 4: the main product and its accessories
match the query equally well, and popularity breaks the tie.
"""
import math

from search.dense import minmax


def rrf(rankings, k=60):
    """rankings: list of ranked id lists -> list of (id, score), best first."""
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridSearch:
    def __init__(self, name, engines, depth=100, k=60):
        self.name, self.engines, self.depth, self.k = name, engines, depth, k

    def search(self, query, k=10):
        titles, rankings = {}, []
        for engine in self.engines:
            results = engine.search(query, k=self.depth)
            rankings.append([pid for pid, _, _ in results])
            titles.update({pid: title for pid, _, title in results})
        return [(pid, score, titles[pid]) for pid, score in rrf(rankings, self.k)[:k]]


class PopularityRerank:
    def __init__(self, name, base, ratings, beta=0.3, depth=100):
        self.name, self.base, self.beta, self.depth = name, base, beta, depth
        self.ratings = ratings
        self.log_max = math.log1p(max(ratings.values(), default=0)) or 1.0

    def popularity(self, pid):
        return math.log1p(self.ratings.get(pid) or 0) / self.log_max

    def search(self, query, k=10):
        results = self.base.search(query, k=self.depth)
        if not results:
            return []
        base = minmax([s for _, s, _ in results])
        rescored = [
            (pid, (1 - self.beta) * b + self.beta * self.popularity(pid), title)
            for (pid, _, title), b in zip(results, base)
        ]
        rescored.sort(key=lambda r: -r[1])
        return rescored[:k]
