"""User profiles from live events.

A profile is the user's distinct products from their events, in event-time
order, plus counts. It is rebuilt from app.events for one user at a time
(incremental at user level: one event touches one profile, not a nightly
rebuild of all of them). Rebuilding from the stored events makes the
update idempotent (running a job twice gives the same profile) and
order-independent (a late event lands in its time position, not at the
end). A per-user advisory lock serialises concurrent rebuilds of the same
user, so an older read cannot overwrite a newer one.
"""


def rebuild_profile(conn, schema, user_id):
    """Recompute and store one user's profile. Returns True if it changed."""
    conn.execute("select pg_advisory_xact_lock(hashtext(%s))", (user_id,))
    rows = conn.execute(
        f"select parent_asin, occurred_at from {schema}.events where user_id = %s "
        "order by occurred_at, event_id",
        (user_id,),
    ).fetchall()
    items, seen = [], set()
    for asin, _ in rows:
        if asin not in seen:
            seen.add(asin)
            items.append(asin)
    last = max((t for _, t in rows), default=None)
    changed = conn.execute(
        f"""
        insert into {schema}.user_profiles (user_id, items, n_events, last_event_at)
        values (%s, %s, %s, %s)
        on conflict (user_id) do update
            set items = excluded.items, n_events = excluded.n_events,
                last_event_at = excluded.last_event_at,
                version = {schema}.user_profiles.version + 1, updated_at = now()
            where ({schema}.user_profiles.items, {schema}.user_profiles.n_events)
                  is distinct from (excluded.items, excluded.n_events)
        returning user_id
        """,
        (user_id, items, len(rows), last),
    ).fetchone()
    return changed is not None
