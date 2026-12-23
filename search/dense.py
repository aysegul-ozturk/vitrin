"""Dense (vector) search with pgvector, and text + image fusion.

VectorSearch encodes the query and asks Postgres for the nearest item
vectors (HNSW index, cosine distance). FusionSearch combines a text and
an image vector search: it collects candidates from both, computes both
similarities exactly for every candidate, rescales each to [0, 1] within
the candidate set and mixes them:

    score = alpha * text_similarity + (1 - alpha) * image_similarity

Raw cosine values are not comparable across models (CLIP text-image
similarities sit around 0.2-0.35, bge text-text around 0.5-0.9), hence
the per-query rescaling. Products without an image fall back to their
text score.
"""
SCHEMA = "features"


def to_pgvector(vec):
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def minmax(values):
    present = [v for v in values if v is not None]
    if not present:
        return values
    lo, hi = min(present), max(present)
    span = hi - lo
    return [None if v is None else (1.0 if span == 0 else (v - lo) / span) for v in values]


class VectorSearch:
    def __init__(self, name, table, encode_query, titles, conn, schema=SCHEMA):
        self.name = name
        self.table = f"{schema}.{table}"
        self.encode_query = encode_query
        self.titles = titles
        self.conn = conn

    def search_vector(self, vec, k):
        # ef_search must be >= k or HNSW returns fewer than k results
        self.conn.execute("select set_config('hnsw.ef_search', %s, false)", (str(max(100, 2 * k)),))
        rows = self.conn.execute(
            f"select parent_asin, 1 - (embedding <=> %s::vector) as sim from {self.table} "
            f"order by embedding <=> %s::vector limit %s",
            (to_pgvector(vec), to_pgvector(vec), k),
        ).fetchall()
        return [(asin, float(sim), self.titles.get(asin, "")) for asin, sim in rows if asin in self.titles]

    def search(self, query, k=10):
        return self.search_vector(self.encode_query(query), k)


class FusionSearch:
    def __init__(self, name, text, image, alpha=0.5, depth=200):
        self.name = name
        self.text, self.image = text, image
        self.alpha, self.depth = alpha, depth

    def search(self, query, k=10):
        qt, qi = self.text.encode_query(query), self.image.encode_query(query)
        candidates = {a for a, _, _ in self.text.search_vector(qt, self.depth)}
        candidates |= {a for a, _, _ in self.image.search_vector(qi, self.depth)}
        if not candidates:
            return []
        rows = self.text.conn.execute(
            f"""
            select c.asin, 1 - (t.embedding <=> %s::vector), 1 - (i.embedding <=> %s::vector)
            from unnest(%s::text[]) as c(asin)
            join {self.text.table} t on t.parent_asin = c.asin
            left join {self.image.table} i on i.parent_asin = c.asin
            """,
            (to_pgvector(qt), to_pgvector(qi), sorted(candidates)),
        ).fetchall()
        asins = [r[0] for r in rows]
        text_scores = minmax([float(r[1]) for r in rows])
        image_scores = minmax([None if r[2] is None else float(r[2]) for r in rows])
        fused = []
        for asin, ts, im in zip(asins, text_scores, image_scores):
            score = ts if im is None else self.alpha * ts + (1 - self.alpha) * im
            fused.append((asin, score, self.text.titles.get(asin, "")))
        fused.sort(key=lambda r: -r[1])
        return fused[:k]
