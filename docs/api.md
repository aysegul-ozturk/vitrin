# API (step 7)

FastAPI service over the offline system: the same search systems,
generators, features and ranker that were evaluated, loaded once at
startup.

## Run

```bash
make serving-model   # train the served ranker (cutoff = end of data), ~1 min
make api-local       # on the host, http://localhost:8000/docs
make api             # or in Docker (CPU), same port
```

The container mounts `./data` (BM25 index, embeddings, models) and the
host's Hugging Face cache, so nothing large is baked into the image and the
models are not downloaded again.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | loaded search systems, catalog size, snapshot cutoff |
| GET | `/search?q=&k=10&system=` | search; default system `dense_full` (see docs/observability.md for why not `fusion_full_image`), any system from `make systems` via `system=` |
| GET | `/recommend?user_id=&k=10&explain=true` | LambdaMART over the union of candidates; each result lists up to three features that pushed it up most |
| POST | `/events` | `{"event_id", "user_id", "parent_asin", "event_type": "purchase"\|"review", "occurred_at"}` → 202 |
| GET | `/users/examples?n=8` | known users with 3-20 past purchases (for the demo) |
| GET | `/users/{user_id}/history?k=10` | most recent first: processed live events (`source: "event"`), then the base snapshot (`"history"`) |

```bash
curl "localhost:8000/search?q=ps5+dualsense+controller&k=5"
curl "localhost:8000/recommend?user_id=<a user from marts.fct_interactions>&k=5"
curl -X POST localhost:8000/events -H 'content-type: application/json' \
  -d '{"event_id":"e1","user_id":"demo","parent_asin":"B08H99BPJN","occurred_at":"2023-09-20T10:00:00"}'
curl "localhost:8000/recommend?user_id=demo&k=5"   # now based on that purchase
```

## Design notes

- **One code path for features.** The API calls the same
  `recommenders/features.py` as training. At startup it refuses to serve a
  model whose feature list differs from the code's (training-serving skew
  guard).
- **Events are idempotent.** `event_id` is the primary key of `app.events`;
  a repeated event returns `"duplicate": true` and changes nothing. Unknown
  products, missing fields, bad timestamps and unknown event types are
  rejected with 422.
- **Events reach recommendations through the worker.** The base snapshot
  is built from `marts.fct_interactions` up to the served model's cutoff;
  the worker turns stored events into user profiles, which are added to
  that user's history per request (`recommenders/serving.py`,
  `UserOverlay`). Item statistics stay as of the cutoff. See
  docs/events.md.
- **Explanations** come from LightGBM's per-feature contributions
  (`pred_contrib`, TreeSHAP) for the returned items.
- **Latency.** Item-level feature arrays are computed once per snapshot and
  cached; without the cache a request took ~0.7 s, with it ~40 ms on a
  137k-item synthetic catalog (CPU). Step 9 measures p95 under load.
