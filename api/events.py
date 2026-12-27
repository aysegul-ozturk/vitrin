"""Event storage. Events are written idempotently: event_id is the primary
key and a repeated event is ignored, so a client can retry safely."""
from datetime import datetime
from typing import Literal

from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

SCHEMA_SQL = """
create schema if not exists {schema};
create table if not exists {schema}.events (
    event_id    text primary key,
    user_id     text not null,
    parent_asin text not null,
    event_type  text not null,
    occurred_at timestamp not null,
    received_at timestamptz not null default now()
);
create index if not exists events_user_time on {schema}.events (user_id, occurred_at);
"""


class Event(BaseModel):
    event_id: str = Field(min_length=1, max_length=128)
    user_id: str = Field(min_length=1, max_length=128)
    parent_asin: str = Field(min_length=1, max_length=32)
    event_type: Literal["purchase", "review"] = "purchase"
    occurred_at: datetime


class EventStore:
    def __init__(self, dsn, schema="app", pool=None):
        self.schema = schema
        self.pool = pool or ConnectionPool(dsn, min_size=1, max_size=10, open=True)
        with self.pool.connection() as conn:
            conn.execute(SCHEMA_SQL.format(schema=schema))

    def add(self, event: Event) -> bool:
        """True if stored, False if this event_id was already stored."""
        occurred = event.occurred_at.replace(tzinfo=None)  # stored as naive UTC, like the marts
        with self.pool.connection() as conn:
            row = conn.execute(
                f"insert into {self.schema}.events (event_id, user_id, parent_asin, event_type, occurred_at) "
                "values (%s, %s, %s, %s, %s) on conflict (event_id) do nothing returning event_id",
                (event.event_id, event.user_id, event.parent_asin, event.event_type, occurred),
            ).fetchone()
        return row is not None

    def history(self, user_id):
        with self.pool.connection() as conn:
            return conn.execute(
                f"select parent_asin, occurred_at from {self.schema}.events where user_id = %s order by occurred_at",
                (user_id,),
            ).fetchall()

    def close(self):
        self.pool.close()
