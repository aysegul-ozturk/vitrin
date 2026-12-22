"""Load evaluation data from the dbt marts."""
from collections import defaultdict
from dataclasses import dataclass

import psycopg

SPLITS = ("train", "val", "test")


@dataclass
class EvalData:
    history: dict[str, set[str]]   # user -> items seen BEFORE the evaluated split
    targets: dict[str, set[str]]   # user -> items interacted with IN the evaluated split
    warm_users: set[str]           # target users with any history before the split
    popular_items: list[str]       # train popularity, most popular first
    catalog_size: int              # products that appear in the k-core


def load(dsn: str, split: str) -> EvalData:
    """Build history and targets for `split` ('val' or 'test').

    History is everything strictly before the evaluated period: train for
    val, train + val for test. Those items are excluded from that user's
    recommendations, since recommending something they already bought
    would inflate scores without being useful.
    """
    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test'")
    history_splits = ["train"] if split == "val" else ["train", "val"]

    history: dict[str, set[str]] = defaultdict(set)
    targets: dict[str, set[str]] = defaultdict(set)

    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            """
            select user_id, parent_asin, split
            from marts.fct_interactions
            where split = any(%s)
            """,
            (history_splits + [split],),
        )
        for user_id, item, row_split in rows:
            if row_split == split:
                targets[user_id].add(item)
            else:
                history[user_id].add(item)

        popular_items = [
            r[0] for r in conn.execute(
                "select parent_asin from marts.item_popularity_train order by popularity_rank, parent_asin"
            )
        ]
        catalog_size = conn.execute(
            "select count(distinct parent_asin) from marts.fct_interactions"
        ).fetchone()[0]

    warm_users = {u for u in targets if u in history}
    return EvalData(dict(history), dict(targets), warm_users, popular_items, catalog_size)
