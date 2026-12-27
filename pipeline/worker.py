"""Background worker for app.jobs.

    python -m pipeline.worker              # run until stopped
    python -m pipeline.worker --once       # drain the queue and exit
    python -m pipeline.worker --retry-failed --once   # requeue failed jobs, then drain

Delivery is at least once:
- jobs are claimed with FOR UPDATE SKIP LOCKED, so several workers can run
  side by side without taking the same job;
- a failed job is retried with exponential backoff and marked 'failed'
  after max_attempts, with the error kept in last_error;
- a job left 'running' by a worker that crashed is returned to the queue
  after the visibility timeout.
Because a job may therefore run more than once, handlers must be
idempotent (profile rebuilds are).

VITRIN_WORKER_FAIL_RATE (0-1) makes a share of jobs fail on purpose, to
exercise the retry path (fault injection).
"""
import argparse
import os
import random
import signal
import time

from psycopg_pool import ConnectionPool

from pipeline.profiles import rebuild_profile
from pipeline.store import SCHEMA_SQL

DSN = os.environ.get("VITRIN_DSN", "postgresql://vitrin:vitrin@localhost:5433/vitrin")


class InjectedFault(RuntimeError):
    pass


def update_profile(conn, schema, payload):
    rebuild_profile(conn, schema, payload["user_id"])


class Worker:
    def __init__(self, pool, schema="app", handlers=None, batch=50, max_attempts=5,
                 visibility_timeout=60, fail_rate=0.0, backoff_base=1.0, seed=None):
        self.pool, self.schema = pool, schema
        self.handlers = handlers or {"update_profile": update_profile}
        self.batch, self.max_attempts = batch, max_attempts
        self.visibility_timeout, self.fail_rate = visibility_timeout, fail_rate
        self.backoff_base = backoff_base  # seconds; retry n waits min(2^n, 60) * base
        self.rng = random.Random(seed)
        self.stats = {"done": 0, "retried": 0, "failed": 0, "recovered": 0}
        with pool.connection() as conn:
            conn.execute(SCHEMA_SQL.format(s=schema))

    def recover_stale(self):
        with self.pool.connection() as conn:
            n = conn.execute(
                f"update {self.schema}.jobs set status = 'pending', locked_at = null "
                "where status = 'running' and locked_at < now() - make_interval(secs => %s)",
                (self.visibility_timeout,),
            ).rowcount
        self.stats["recovered"] += n
        return n

    def requeue_failed(self):
        """Operator action: give permanently failed jobs a fresh set of attempts."""
        with self.pool.connection() as conn:
            return conn.execute(f"update {self.schema}.jobs set status = 'pending', attempts = 0, "
                                "run_after = now() where status = 'failed'").rowcount

    def claim(self):
        with self.pool.connection() as conn:
            return conn.execute(
                f"""
                update {self.schema}.jobs set status = 'running', locked_at = now(), attempts = attempts + 1
                where id in (
                    select id from {self.schema}.jobs
                    where status = 'pending' and run_after <= now()
                    order by id for update skip locked limit %s)
                returning id, kind, payload, attempts
                """,
                (self.batch,),
            ).fetchall()

    def process(self, job_id, kind, payload, attempts):
        try:
            with self.pool.connection() as conn, conn.transaction():
                if self.fail_rate and self.rng.random() < self.fail_rate:
                    raise InjectedFault("injected failure")
                self.handlers[kind](conn, self.schema, payload)
                conn.execute(f"update {self.schema}.jobs set status = 'done', finished_at = now(), "
                             "locked_at = null, last_error = null where id = %s", (job_id,))
            self.stats["done"] += 1
        except Exception as exc:  # recorded on the job, never lost
            final = attempts >= self.max_attempts
            with self.pool.connection() as conn:
                conn.execute(
                    f"update {self.schema}.jobs set status = %s, locked_at = null, last_error = %s, "
                    "run_after = now() + make_interval(secs => %s) where id = %s",
                    ("failed" if final else "pending", f"{type(exc).__name__}: {exc}"[:500],
                     0 if final else min(2 ** attempts, 60) * self.backoff_base, job_id),
                )
            self.stats["failed" if final else "retried"] += 1

    def run_once(self):
        """Process everything that is ready now; returns jobs handled."""
        self.recover_stale()
        handled = 0
        while jobs := self.claim():
            for job in jobs:
                self.process(*job)
            handled += len(jobs)
        return handled

    def drain(self, timeout=30):
        """run_once until no job is pending or running (retries included)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.run_once()
            with self.pool.connection() as conn:
                left = conn.execute(f"select count(*) from {self.schema}.jobs "
                                    "where status in ('pending', 'running')").fetchone()[0]
            if not left:
                return True
            time.sleep(0.05)
        return False

    def lag(self):
        with self.pool.connection() as conn:
            return conn.execute(
                f"select count(*), coalesce(extract(epoch from now() - min(created_at)), 0) "
                f"from {self.schema}.jobs where status = 'pending'").fetchone()


class WorkerMetrics:
    """Prometheus metrics for the worker on http://<host>:<port>/metrics."""

    def __init__(self, port):
        from prometheus_client import Counter, Gauge, start_http_server

        self.jobs = Counter("vitrin_jobs_total", "Jobs handled by outcome", ["outcome"])
        self.pending = Gauge("vitrin_jobs_pending", "Jobs waiting to run")
        self.oldest = Gauge("vitrin_jobs_oldest_pending_seconds", "Age of the oldest pending job (queue lag)")
        self.seen = {}
        start_http_server(port)

    def update(self, worker):
        for outcome, total in worker.stats.items():
            delta = total - self.seen.get(outcome, 0)
            if delta:
                self.jobs.labels(outcome).inc(delta)
            self.seen[outcome] = total
        pending, age = worker.lag()
        self.pending.set(pending)
        self.oldest.set(float(age))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--once", action="store_true", help="drain the queue and exit")
    parser.add_argument("--poll", type=float, default=0.5)
    parser.add_argument("--retry-failed", action="store_true", help="requeue jobs marked failed first")
    parser.add_argument("--metrics-port", type=int, default=int(os.environ.get("VITRIN_WORKER_METRICS_PORT", "9101")),
                        help="Prometheus metrics port; 0 disables")
    args = parser.parse_args()

    pool = ConnectionPool(DSN, min_size=1, max_size=4, open=True)
    worker = Worker(pool, fail_rate=float(os.environ.get("VITRIN_WORKER_FAIL_RATE", "0")))
    if args.retry_failed:
        print(f"requeued {worker.requeue_failed()} failed jobs")
    if args.once:
        worker.drain(timeout=3600)
        print(worker.stats)
        return
    metrics = WorkerMetrics(args.metrics_port) if args.metrics_port else None
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    last_report = time.time()
    print("worker started", flush=True)
    while running:
        if not worker.run_once():
            time.sleep(args.poll)
        if metrics:
            metrics.update(worker)
        if time.time() - last_report > 10:
            pending, age = worker.lag()
            print(f"{worker.stats} pending={pending} oldest_pending_s={age:.1f}", flush=True)
            last_report = time.time()
    pool.close()


if __name__ == "__main__":
    main()
