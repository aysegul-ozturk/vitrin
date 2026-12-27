# Roadmap

Scope is frozen after step 6: no new features go into the MVP. Ideas go
here and are picked up only after step 12, or when a measured need
appears.

## Step 10 (deploy and CI): done, with a changed deploy goal

- **Deploy**: no always-on server (decision 0003: free hosts either lack
  the memory the encoders need or had no capacity). Instead: one-command
  stack (`make api`), CI that builds both images, and `make share` for a
  public link to the demo on demand.
- **CI**: GitHub Actions runs dbt build, the tests and an evaluation smoke
  run on synthetic data, and builds the API and demo images.

## Step 10 details (MLflow, demo)

- **MLflow**: done, see `docs/mlops.md`. Two changes from this plan: the
  API image reads the champion exported to `data/models/` (MLflow stays
  out of the image; the registry alias works for local runs), and the
  promotion gate runs in `make serving-model`, where the data is; CI tests
  the gate on a temporary registry.
- **Streamlit demo**: done (`demo/app.py`, `make demo` locally, port 8501
  in `make api`). Three views as planned: two search systems side by side,
  recommendations with history and reasons, and a live purchase that goes
  through the outbox and worker and shows the list before and after. The
  API gained `/users/examples` and `/users/{id}/history` for it. Deployed
  with the live demo; the README GIF and video in step 12 come from it.
## Step 11 (evaluation quality): done

- Label agreement with kappa and bootstrap intervals (`make agreement`).
- A scripted LLM judge (`eval/llm_judge.py`); the free local model failed
  the bar (quadratic kappa 0.14 vs 0.60), so labels stay chat-made.
- 153 pre-registered holdout queries, labelled (5,830 pairs) but not
  audited: the audit round was discarded.
- Holdout results and sensitivity checks in `docs/evaluation.md`: only
  "the image helps a title-only text" holds under all grade maps.

## Step 12 (presentation): done

- `docs/system-design.md` written from the system as built, with the
  architecture diagram (Mermaid, renders on GitHub), request paths,
  data model, failure handling, decisions, scaling and limits.
- README rewritten around results, architecture and running it;
  `make help` lists every target.
- Demo GIF and MP4 in `docs/assets/`, cut from a screen recording of the
  Streamlit demo (browser bar cropped, idle parts removed, 1.25× speed);
  `make gif IN=<recording>` makes a new one.

## Planned for step 12 (presentation)

- **Final system design document** (`docs/system-design.md`), written from
  the system as built, replacing the step 1 draft in `docs/design.md` as
  the main reference:
  - architecture diagram, left to right: raw data, dbt layers, embeddings
    and indexes, candidate generation and ranking, API, events, worker,
    monitoring;
  - request paths with measured latency per stage (search, recommend,
    events) and the offline paths (batch build, training, evaluation);
  - data model: schemas and tables, keys, what is recomputed and when;
  - consistency and failure handling: idempotency, transactional outbox,
    at-least-once jobs, late and malformed events, readiness;
  - the decisions and their alternatives (Postgres + pgvector vs a vector
    database, jobs table vs Kafka, LambdaMART vs neural rankers, single VM
    vs Kubernetes), each with the measurement or constraint behind it;
  - scaling: capacity of the current setup from the step 9 load tests, and
    what would change at 10x and 100x traffic or catalog size (read
    replicas, multiple API processes, sharded or dedicated ANN index,
    message queue, feature store, online learning);
  - known limits and open problems from the evaluations.
  Doubles as preparation for system design interviews.

## After the MVP

- Serve recent popularity directly to users without history (the ranker
  loses to it on cold users on both validation and test).
- Train the ranker on more than one 90-day window, or on a window from the
  same season as the evaluated period, to reduce seasonal shift.
- Better candidate generators: the ranker can only reorder what they find.

- Re-ranker over hybrid search candidates (hybrid has the best Recall@50
  but not the best NDCG@10; see docs/evaluation.md).
- Query rewriting for abbreviations ("zelda botw") with an LLM, compared
  against the no-LLM baseline.
- Deduplicate listings of the same product in search results.
- Tune fusion alpha and generator depths on a separate query set.
- Two-tower retrieval and a session-based sequential recommender.
- MovieLens as a second dataset (continues the thesis work).
