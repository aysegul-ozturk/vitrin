"""Interactions and point-in-time snapshots.

Every feature and candidate in the recommendation pipeline is computed
from a Snapshot: the interactions strictly before a cutoff time. Training
uses a cutoff before the validation period and labels from the window
right after it; evaluation uses the start of the evaluated split. Since
nothing in a Snapshot can see interactions at or after its cutoff, future
data cannot leak into features (tests/test_point_in_time.py checks this).
"""
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import psycopg
import yaml

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")
RECENT_DAYS = 90


def split_dates(project_file=Path(__file__).resolve().parent.parent / "dbt" / "dbt_project.yml"):
    """val_start and test_start from the dbt vars, so Python and SQL agree."""
    vars_ = yaml.safe_load(Path(project_file).read_text())["vars"]
    return datetime.fromisoformat(vars_["val_start"]), datetime.fromisoformat(vars_["test_start"])


@dataclass
class Interactions:
    """All k-core interactions, sorted by time."""
    users: list
    items: list
    ts: list  # datetime

    @classmethod
    def from_rows(cls, rows):
        rows = sorted(rows, key=lambda r: (r[2], r[0], r[1]))
        return cls([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])

    @classmethod
    def load(cls, dsn=DSN):
        with psycopg.connect(dsn) as conn:
            rows = conn.execute("select user_id, parent_asin, interacted_at from marts.fct_interactions").fetchall()
        return cls.from_rows(rows)

    def window(self, start, end):
        """user -> set of items with start <= ts < end (labels / targets)."""
        out = defaultdict(set)
        for u, i, t in zip(self.users, self.items, self.ts):
            if start <= t < end:
                out[u].add(i)
        return dict(out)

    def items_available(self, end):
        """Items whose first interaction is before `end`: products that exist
        during a period ending at `end`. Later releases are not recommendable."""
        first = {}
        for i, t in zip(self.items, self.ts):
            first.setdefault(i, t)
        return {i for i, t in first.items() if t < end}


class Snapshot:
    """What was known at `cutoff`: only interactions with ts < cutoff."""

    def __init__(self, inter: Interactions, cutoff: datetime, recent_days=RECENT_DAYS):
        self.cutoff = cutoff
        recent_start = cutoff - timedelta(days=recent_days)
        self.history = defaultdict(list)   # user -> items in time order
        self.user_last = {}
        self.item_count = Counter()
        self.item_recent = Counter()
        self.item_first = {}
        self.item_last = {}
        for u, i, t in zip(inter.users, inter.items, inter.ts):
            if t >= cutoff:
                break  # sorted by time
            self.history[u].append(i)
            self.user_last[u] = t
            self.item_count[i] += 1
            if t >= recent_start:
                self.item_recent[i] += 1
            self.item_first.setdefault(i, t)
            self.item_last[i] = t
        self.history = dict(self.history)

    def popular(self, recent=False, n=None):
        counts = self.item_recent if recent else self.item_count
        return [i for i, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]

    def days_since(self, t):
        return (self.cutoff - t).total_seconds() / 86400 if t is not None else np.nan
