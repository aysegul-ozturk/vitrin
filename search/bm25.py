"""BM25 keyword search over the product catalog (marts.dim_products).

    python -m search.bm25 build            # build and save the index
    python -m search.bm25 query "zelda switch"

BM25 scores a product higher when it contains the query words, especially
rare words (a match on "zelda" counts more than a match on "game"), with
diminishing returns for repeating a word and a penalty for very long text.
This is the keyword baseline that dense and hybrid search will be compared
against.
"""
import json
import os
import sys
from pathlib import Path

import bm25s
import psycopg

from search.timing import stage

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
INDEX_DIR = Path(os.environ.get("VITRIN_INDEX_DIR", "data/indexes/bm25"))


def product_text(title, store, features, description):
    """The text that gets indexed. Title is repeated so a title match
    outweighs the same word buried in a long description."""
    parts = [title or "", title or "", store or "", features or "", description or ""]
    return " ".join(p for p in parts if p)


class BM25Search:
    name = "bm25"

    def __init__(self, retriever, ids, titles):
        self.retriever = retriever
        self.ids = ids
        self.titles = titles

    @classmethod
    def build(cls, docs):
        """docs: iterable of (parent_asin, title, text)."""
        ids, titles, texts = [], [], []
        for parent_asin, title, text in docs:
            ids.append(parent_asin)
            titles.append(title)
            texts.append(text)
        retriever = bm25s.BM25()
        retriever.index(bm25s.tokenize(texts, stopwords="en", show_progress=False), show_progress=False)
        return cls(retriever, ids, titles)

    def search(self, query, k=10):
        """Ranked list of (parent_asin, score, title), best first."""
        with stage("bm25"):
            tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
            if not tokens.vocab:  # query had only stopwords
                return []
            k = min(k, len(self.ids))
            docs, scores = self.retriever.retrieve(tokens, k=k, show_progress=False)
        return [
            (self.ids[d], float(s), self.titles[d])
            for d, s in zip(docs[0], scores[0])
            if s > 0
        ]

    def save(self, path=INDEX_DIR):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(path))
        (path / "products.json").write_text(json.dumps({"ids": self.ids, "titles": self.titles}))

    @classmethod
    def load(cls, path=INDEX_DIR):
        path = Path(path)
        meta = json.loads((path / "products.json").read_text())
        return cls(bm25s.BM25.load(str(path)), meta["ids"], meta["titles"])


def catalog_docs(dsn=DSN):
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            """
            select parent_asin, title, store, features_text, description_text
            from marts.dim_products
            where title is not null
            order by parent_asin
            """
        )
        for parent_asin, title, store, features, description in rows:
            yield parent_asin, title, product_text(title, store, features, description)


def main(argv):
    if len(argv) >= 1 and argv[0] == "build":
        index = BM25Search.build(catalog_docs())
        index.save()
        print(f"indexed {len(index.ids)} products -> {INDEX_DIR}/")
    elif len(argv) >= 2 and argv[0] == "query":
        index = BM25Search.load()
        for rank, (pid, score, title) in enumerate(index.search(" ".join(argv[1:]), k=10), start=1):
            print(f"{rank:2d}. {score:6.2f}  {pid}  {title}")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
