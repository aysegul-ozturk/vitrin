"""Replay real interactions as live events, with injected faults.

    python -m pipeline.simulator                      # replay everything after the model's cutoff
    python -m pipeline.simulator --limit 2000 --wait  # smaller run, wait for the worker, verify

Interactions from marts.fct_interactions after the served model's cutoff
(data/models/lambdamart_serving.json) are sent to POST /events in time
order. On top of them the simulator injects:

- duplicates: the same event (same event_id) sent again a little later;
- late events: an event held back and sent after newer ones, keeping its
  original occurred_at;
- malformed events: extra garbage (missing field, impossible timestamp,
  unknown product, unknown event type, empty id), which must be rejected.

Network errors and 5xx answers are retried with the same event_id, which
is safe because the API is idempotent. With --wait the simulator waits
until the worker has processed every job and then checks that each
user's profile equals the profile built in one batch from the same
interactions ("replay equals batch").
"""
import argparse
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import psycopg

from pipeline.worker import DSN
from recommenders.serving import SERVING_MODEL

MALFORMED_KINDS = ("missing_user", "bad_timestamp", "unknown_product", "bad_event_type", "empty_id")


@dataclass
class Faults:
    duplicate: float = 0.05
    late: float = 0.05
    late_shift: int = 300       # a late event is delivered this many events later
    malformed: float = 0.02
    seed: int = 7


def event_id(user, item, ts):
    return hashlib.md5(f"{user}|{item}|{ts.isoformat()}".encode()).hexdigest()[:24]


def make_event(user, item, ts):
    return {"event_id": event_id(user, item, ts), "user_id": user, "parent_asin": item,
            "event_type": "review", "occurred_at": ts.isoformat()}


def corrupt(event, kind):
    bad = dict(event, event_id="bad-" + event["event_id"])
    if kind == "missing_user":
        bad.pop("user_id")
    elif kind == "bad_timestamp":
        bad["occurred_at"] = "2023-13-45T25:61:00"
    elif kind == "unknown_product":
        bad["parent_asin"] = "B000000000"
    elif kind == "bad_event_type":
        bad["event_type"] = "click"
    elif kind == "empty_id":
        bad["event_id"] = ""
    return bad


def plan(rows, faults: Faults):
    """[(label, payload)] in send order; labels: valid, duplicate, late, malformed:<kind>."""
    rng = random.Random(faults.seed)
    keyed = []  # (send position, tie-breaker, label, payload)
    for n, (user, item, ts) in enumerate(rows):
        event = make_event(user, item, ts)
        if rng.random() < faults.late:
            keyed.append((n + faults.late_shift, n, "late", event))
        else:
            keyed.append((n, n, "valid", event))
        if rng.random() < faults.duplicate:
            keyed.append((n + rng.randint(1, 50), n, "duplicate", event))
        if rng.random() < faults.malformed:
            kind = rng.choice(MALFORMED_KINDS)
            keyed.append((n, n, f"malformed:{kind}", corrupt(event, kind)))
    keyed.sort(key=lambda k: (k[0], k[1]))
    return [(label, payload) for _, _, label, payload in keyed]


def send(planned, client, retries=3):
    """POST every event; returns Counter of (label, outcome)."""
    outcomes = Counter()
    for label, payload in planned:
        for attempt in range(retries + 1):
            try:
                r = client.post("/events", json=payload)
            except Exception:  # connection problems: retry with the same event_id
                if attempt == retries:
                    outcomes[(label, "error")] += 1
                time.sleep(0.2 * (attempt + 1))
                continue
            if r.status_code >= 500 and attempt < retries:
                time.sleep(0.2 * (attempt + 1))
                continue
            if r.status_code == 202:
                outcomes[(label, "duplicate" if r.json()["duplicate"] else "stored")] += 1
            elif r.status_code == 422:
                outcomes[(label, "rejected")] += 1
            else:
                outcomes[(label, f"http_{r.status_code}")] += 1
            break
    return outcomes


def check_outcomes(outcomes, planned, already_stored=0):
    """The delivery guarantees, as a list of (check, passed, detail).

    Counted per event, not per label: a duplicate can reach the API before
    a late original, and then the duplicate is the copy that gets stored.
    already_stored: planned events that were stored by an earlier run; the
    API must answer "duplicate" for them too (re-running a replay is safe)."""
    real = [p["event_id"] for label, p in planned if not label.startswith("malformed")]
    unique = len(set(real)) - already_stored
    repeats = len(real) - len(set(real)) + already_stored
    stored = sum(v for (label, o), v in outcomes.items() if not label.startswith("malformed") and o == "stored")
    dupes = sum(v for (label, o), v in outcomes.items() if not label.startswith("malformed") and o == "duplicate")
    malformed = sum(1 for label, _ in planned if label.startswith("malformed"))
    rejected = sum(v for (label, o), v in outcomes.items() if label.startswith("malformed") and o == "rejected")
    return [
        ("every real event stored exactly once", stored == unique, f"{stored}/{unique}"),
        ("repeated deliveries recognised as duplicates", dupes == repeats, f"{dupes}/{repeats}"),
        ("malformed events rejected", rejected == malformed, f"{rejected}/{malformed}"),
    ]


def count_already_stored(conn, schema, planned):
    ids = list({p["event_id"] for label, p in planned if not label.startswith("malformed")})
    exists = conn.execute(f"select to_regclass(%s)", (f"{schema}.events",)).fetchone()[0]
    if exists is None:
        return 0
    return conn.execute(f"select count(*) from {schema}.events where event_id = any(%s)", (ids,)).fetchone()[0]


def batch_profiles(rows):
    """user -> distinct items in time order, built in one pass (the reference).
    rows: (user, item, occurred_at)."""
    out = {}
    for user, item, _ in sorted(rows, key=lambda r: (r[2], event_id(*r))):
        items = out.setdefault(user, [])
        if item not in items:
            items.append(item)
    return out


def verify_profiles(conn, schema, rows):
    """Compare the worker-built profiles of the replayed users with a one-pass
    build over all their stored events (earlier replays included). That every
    real event was stored exactly once is checked separately, from the
    API's answers."""
    users = sorted({u for u, _, _ in rows})
    events = conn.execute(f"select user_id, parent_asin, occurred_at from {schema}.events "
                          "where user_id = any(%s)", (users,)).fetchall()
    expected = batch_profiles(events)
    stored = dict(conn.execute(f"select user_id, items from {schema}.user_profiles "
                               "where user_id = any(%s)", (users,)).fetchall())
    mismatched = [u for u, items in expected.items() if stored.get(u) != items]
    return len(expected), mismatched


def wait_for_worker(conn, schema, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        pending, failed = conn.execute(
            f"select count(*) filter (where status in ('pending', 'running')), "
            f"count(*) filter (where status = 'failed') from {schema}.jobs").fetchone()
        if not pending:
            return failed
        time.sleep(1)
    raise TimeoutError("worker did not finish in time")


def load_rows(dsn, start, end=None, limit=None):
    sql = "select user_id, parent_asin, interacted_at from marts.fct_interactions where interacted_at >= %s"
    params = [start]
    if end:
        sql += " and interacted_at < %s"
        params.append(end)
    sql += " order by interacted_at, user_id, parent_asin"
    if limit:
        sql += " limit %s"
        params.append(limit)
    with psycopg.connect(dsn) as conn:
        return conn.execute(sql, params).fetchall()


def main():
    import httpx

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--start", type=datetime.fromisoformat, help="default: the served model's cutoff")
    parser.add_argument("--end", type=datetime.fromisoformat)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--duplicate", type=float, default=Faults.duplicate)
    parser.add_argument("--late", type=float, default=Faults.late)
    parser.add_argument("--malformed", type=float, default=Faults.malformed)
    parser.add_argument("--seed", type=int, default=Faults.seed)
    parser.add_argument("--wait", action="store_true", help="wait for the worker, then verify profiles")
    parser.add_argument("--schema", default="app")
    parser.add_argument("--verify-only", action="store_true",
                        help="send nothing; wait for the worker and verify the given range")
    args = parser.parse_args()

    start = args.start or datetime.fromisoformat(json.loads(SERVING_MODEL.with_suffix(".json").read_text())["cutoff"])
    rows = load_rows(DSN, start, args.end, args.limit)
    if args.verify_only:
        with psycopg.connect(DSN) as conn:
            failed = wait_for_worker(conn, args.schema, timeout=1800)
            users, mismatched = verify_profiles(conn, args.schema, rows)
        print(f"{failed} failed jobs; {users - len(mismatched)}/{users} profiles match the batch build")
        return
    planned = plan(rows, Faults(args.duplicate, args.late, Faults.late_shift, args.malformed, args.seed))
    with psycopg.connect(DSN) as conn:
        already = count_already_stored(conn, args.schema, planned)
    print(f"replaying {len(rows)} interactions from {start:%Y-%m-%d} as {len(planned)} deliveries"
          + (f" ({already} events already stored by an earlier run)" if already else ""))
    t0 = time.time()
    with httpx.Client(base_url=args.api, timeout=30) as client:
        outcomes = send(planned, client)
    took = time.time() - t0
    print(f"sent in {took:.0f}s ({len(planned) / took:.0f} events/s)")
    for (label, outcome), n in sorted(outcomes.items()):
        print(f"  {label:28s} {outcome:10s} {n}")
    checks = check_outcomes(outcomes, planned, already)
    report = {"interactions": len(rows), "deliveries": len(planned), "already_stored": already,
              "seconds": round(took, 1),
              "outcomes": {f"{l}|{o}": n for (l, o), n in outcomes.items()}}
    if args.wait:
        with psycopg.connect(DSN) as conn:
            failed = wait_for_worker(conn, args.schema, timeout=1800)
            users, mismatched = verify_profiles(conn, args.schema, rows)
        checks.append(("no job failed permanently", failed == 0, f"{failed} failed"))
        checks.append(("replay equals batch (profiles)", not mismatched,
                       f"{users - len(mismatched)}/{users} users match"))
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    report["checks"] = [{"check": n, "passed": ok, "detail": d} for n, ok, d in checks]
    Path("results").mkdir(exist_ok=True)
    Path("results/simulation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
