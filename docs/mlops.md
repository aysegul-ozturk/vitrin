# Experiment tracking and the model registry (step 10)

MLflow with a local SQLite store (`mlruns/mlflow.db`, artifacts under
`mlruns/artifacts/`, both ignored by git). No tracking server: one person
runs the experiments, and a file store is enough. `make mlflow-ui` opens
the UI on port 5001 (5000 is taken by AirPlay on macOS).

## What is tracked

| run | experiment | logged |
|---|---|---|
| `make recommend`, `make recommend-test` | `recommendation-experiments` | split, snapshot date, user count; every model x user group x metric (about 600 metrics); the Markdown and JSON reports |
| `make serving-model` | `serving-ranker` | cutoff, label and evaluation windows, best iteration; forward-holdout metrics for the ranker and for recent popularity; the model itself, registered as `vitrin-ranker` |

Metric names are `model.group.metric`, with `@` written as `_at_`
(`lambdamart.all.ndcg_at_10`), because MLflow does not allow `@` or `+`.

## Promotion

`make serving-model` trains on the data before the cutoff and then
evaluates on the 90 days after it (forward holdout: the snapshot is taken
at the cutoff, as the API sees it). The new version gets these tags:
`cutoff`, `eval_window` (for example `2023-04-01+90d`) and `eval.ndcg_at_10`.

It becomes `@champion` only if:

1. there is no champion yet, or
2. the champion was evaluated on the **same window** and the new version's
   NDCG@10 is not lower by more than 0.0005.

Scores from different windows are never compared: a later window has
different users and items, so a higher number would not mean a better
model. Moving to a new window (retraining on newer data) is an explicit
decision: `--force`. A model trained to the end of the data has no forward
window and also needs `--force`.

Why a tolerance: on the validation split the paired test could not
separate differences of this size (step 6), so blocking a release over
them would be blocking on noise.

First real run (`make serving-model`, cutoff 2023-04-01, Video_Games):
best iteration 92 on 1.12 M training rows; forward window 2023-04-01+90d,
10,890 users: LambdaMART NDCG@10 0.0279 vs recent popularity 0.0209
(+33%). Registered as v1 and promoted (no champion yet). The forward
window is closer to the replay period than the step 6 test split, and the
gap to recent popularity is in line with step 6 (+20% on test).

## Serving and rollback

The API image does not include MLflow (about 150 MB of dependencies for
one file). `make export-champion` writes the champion to
`data/models/lambdamart_serving.{txt,json}`, the files the API already
reads and checks against its feature list. Locally the API can read the
registry directly: `VITRIN_MODEL_URI=models:/vitrin-ranker@champion make api-local`.

Rollback: `make models` lists the versions, `make rollback V=3` moves the
alias back and exports that version. Restart the API to load it.

## CI

CI has no real data, so it cannot train or evaluate a real model. It runs
the registry tests (`tests/test_tracking.py`) against a temporary SQLite
store: the first version is promoted, a worse one is not, a slightly worse
one within the tolerance is, scores from different windows are not
compared, `--force` overrides, rollback works, and the loaded champion
predicts like the registered booster. The gate itself runs where the data
is: in `make serving-model`.

## Not done

- No remote tracking server or shared artifact store: one user.
- Search systems are not registered; they have no trained weights here
  (BM25 index, pretrained encoders) and are compared in `docs/evaluation.md`.
- No automatic retraining schedule; retraining is a manual `make serving-model`.
