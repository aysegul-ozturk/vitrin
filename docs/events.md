# Events, worker and fault injection (step 8)

## Flow

```
simulator ──POST /events──▶ API ──one transaction──▶ app.events + app.jobs
                                                         │
                         worker (FOR UPDATE SKIP LOCKED) ◀┘
                                   │ rebuild that user's profile
                                   ▼
                          app.user_profiles ──▶ GET /recommend
```

- The served ranker and the API's base snapshot end at `REPLAY_FROM`
  (default 2023-04-01). The ~22k real interactions after it are not known
  to the API until the simulator sends them as events.
- `POST /events` writes the event and its `update_profile` job in one
  transaction (transactional outbox). A repeated `event_id` writes nothing.
- The worker rebuilds the profile of the event's user from that user's
  stored events: distinct products in event-time order. `GET /recommend`
  reads the profile, not the raw events, and reports `pending_events`
  (stored but not processed yet): reads are eventually consistent.

## Guarantees and how they are tested

| Fault | Handling | Test |
|---|---|---|
| Same event sent twice | `event_id` primary key; second write is a no-op, no second job | `test_duplicate_event_creates_one_row_and_one_job`, simulator check |
| Event arrives after newer ones | profile is rebuilt in `occurred_at` order, so a late event lands in place | `test_late_event_lands_in_time_order` |
| Malformed event (missing field, bad timestamp, unknown product, unknown type, empty id) | rejected with 422, never stored | `test_bad_events_are_rejected`, simulator check |
| Job runs twice (at-least-once delivery) | rebuild from stored events is idempotent; version only changes when content does | `test_profile_rebuild_is_idempotent` |
| Handler fails | retried with exponential backoff, `failed` after `max_attempts` with the error kept | `test_transient_failures_are_retried`, `test_permanent_failure_is_recorded_not_lost` |
| Worker crashes mid-job | job left `running` returns to the queue after the visibility timeout | `test_job_of_a_crashed_worker_is_recovered` |
| Several workers | `SKIP LOCKED` claims; per-user advisory lock serialises rebuilds | `test_concurrent_workers_process_each_job_once` |
| All of the above together | replay with faults and a worker failing 30% of jobs; profiles equal a one-pass build | `test_replay_with_faults_equals_batch` |

## Running a replay

```bash
make serving-model      # ranker + snapshot end at REPLAY_FROM
make api-local          # terminal 1
make worker             # terminal 2
make simulate-small     # terminal 3: 2,000 interactions, waits and verifies
make simulate           # everything after REPLAY_FROM
```

The simulator prints each delivery type with its outcome and five checks:
every real event stored exactly once, repeated deliveries recognised,
malformed events rejected, no job failed permanently, and replay equals
batch (worker-built profiles match a one-pass build over the stored
events). The report goes to `results/simulation.json`.

`VITRIN_WORKER_FAIL_RATE=0.2 make worker` makes a fifth of jobs fail on
purpose. With five attempts per job, about 0.2^5 = 0.03% of jobs fail every
attempt; they stay `failed` with their error and `make requeue-failed`
gives them another round.

Re-running a replay is safe: events already stored by an earlier run are
answered as duplicates and nothing is written twice. The simulator counts
them before sending and adjusts its checks.

## Measured on the real Video_Games data

- 2,000 interactions (2,126 deliveries): ~410 events/s, all five checks pass,
  1,469 profiles match.
- Full replay after 2023-04-01, 21,847 interactions (23,391 deliveries,
  478 malformed), started right after the 2,000-event run: ~390 events/s;
  the 2,000 events from the first run came back as duplicates, all 478
  malformed events were rejected, no job failed, and all 12,746 profiles
  matched the one-pass build.

## Measured on a 4.6M-interaction synthetic database

- 3,000 interactions, 3,193 deliveries (127 repeats, 156 late, 66
  malformed): sent at ~510 events/s; all five checks pass.
- 5,000 interactions with the worker failing 20% of jobs and killed with
  `kill -9` mid-run: 914 retries, 3 jobs failed all five attempts (expected
  ≈ 2.6), so 3 of 4,991 profiles were stale until `make requeue-failed`,
  after which all matched.
