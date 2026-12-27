"""Postgres tables for live events and the work they trigger.

    app.events         every accepted event, event_id is the primary key
    app.jobs           work queue; one 'update_profile' job per new event
    app.user_profiles  per-user state maintained by the worker

Writing an event and enqueuing its job happen in one transaction
(transactional outbox): either both exist or neither, so no event is
lost between the API and the worker, and a duplicate event_id creates
neither a second row nor a second job.
"""
import json

from psycopg_pool import ConnectionPool

SCHEMA_SQL = """
create schema if not exists {s};
create table if not exists {s}.events (
    event_id    text primary key,
    user_id     text not null,
    parent_asin text not null,
    event_type  text not null,
    occurred_at timestamp not null,
    received_at timestamptz not null default now()
);
create index if not exists events_user_time on {s}.events (user_id, occurred_at);
create table if not exists {s}.jobs (
    id          bigserial primary key,
    kind        text not null,
    dedupe_key  text not null,
    payload     jsonb not null,
    status      text not null default 'pending'
                check (status in ('pending', 'running', 'done', 'failed')),
    attempts    int not null default 0,
    run_after   timestamptz not null default now(),
    locked_at   timestamptz,
    last_error  text,
    created_at  timestamptz not null default now(),
    finished_at timestamptz,
    unique (kind, dedupe_key)
);
create index if not exists jobs_ready on {s}.jobs (run_after, id) where status = 'pending';
create table if not exists {s}.user_profiles (
    user_id       text primary key,
    items         text[] not null,
    n_events      int not null,
    last_event_at timestamp,
    version       int not null default 1,
    updated_at    timestamptz not null default now()
);
"""


class EventStore:
    def __init__(self, dsn, schema="app", pool=None):
        self.schema = schema
        self.pool = pool or ConnectionPool(dsn, min_size=1, max_size=10, open=True)
        with self.pool.connection() as conn:
            conn.execute(SCHEMA_SQL.format(s=schema))

    def add(self, event) -> bool:
        """Store the event and enqueue its profile update. False if the
        event_id was already stored (nothing is written then)."""
        occurred = event.occurred_at.replace(tzinfo=None)  # naive UTC, like the marts
        with self.pool.connection() as conn, conn.transaction():
            row = conn.execute(
                f"insert into {self.schema}.events (event_id, user_id, parent_asin, event_type, occurred_at) "
                "values (%s, %s, %s, %s, %s) on conflict (event_id) do nothing returning event_id",
                (event.event_id, event.user_id, event.parent_asin, event.event_type, occurred),
            ).fetchone()
            if row is None:
                return False
            conn.execute(
                f"insert into {self.schema}.jobs (kind, dedupe_key, payload) values ('update_profile', %s, %s) "
                "on conflict (kind, dedupe_key) do nothing",
                (event.event_id, json.dumps({"user_id": event.user_id})),
            )
        return True

    def profile(self, user_id):
        """(items in event-time order, n_events, last_event_at) or None."""
        with self.pool.connection() as conn:
            return conn.execute(
                f"select items, n_events, last_event_at from {self.schema}.user_profiles where user_id = %s",
                (user_id,),
            ).fetchone()

    def event_count(self, user_id):
        with self.pool.connection() as conn:
            return conn.execute(f"select count(*) from {self.schema}.events where user_id = %s",
                                (user_id,)).fetchone()[0]

    def close(self):
        self.pool.close()
