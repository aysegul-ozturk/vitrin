"""Experiment tracking and the model registry (MLflow, local SQLite store).

Runs go to mlruns/mlflow.db with artifacts under mlruns/artifacts; browse
them with `make mlflow-ui`. No server is needed.

The served ranker is registered as `vitrin-ranker`. A new version becomes
the `champion` only if it scores at least as well as the current champion
on the same evaluation window (see promote). The API image does not carry
MLflow: `make export-champion` writes the champion to data/models/, where
the API reads it. Locally, VITRIN_MODEL_URI=models:/vitrin-ranker@champion
makes the API load straight from the registry.

Tracking is optional: without mlflow installed, or with VITRIN_MLFLOW=0,
every function here does nothing, so the tests and CI run without it.
"""
from __future__ import annotations

import os
import re
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

# MLflow sends usage telemetry by default; a local research tool should not.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "mlruns"
MODEL_NAME = "vitrin-ranker"
ALIAS = "champion"
PROMOTION_METRIC = "ndcg_at_10"
# A candidate may score this much below the champion and still be promoted:
# differences this small are noise at our evaluation sizes (step 6).
TOLERANCE = 0.0005


def tracking_uri():
    return os.environ.get("VITRIN_MLFLOW_URI", f"sqlite:///{STORE / 'mlflow.db'}")


def enabled():
    if os.environ.get("VITRIN_MLFLOW", "1") == "0":
        return False
    try:
        import mlflow  # noqa: F401
    except ImportError:
        return False
    return True


def _mlflow():
    import mlflow

    mlflow.set_tracking_uri(tracking_uri())
    return mlflow


def _experiment(mlflow, name):
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        STORE.mkdir(exist_ok=True)
        artifacts = os.environ.get("VITRIN_MLFLOW_ARTIFACTS", (STORE / "artifacts").as_uri())
        mlflow.create_experiment(name, artifact_location=artifacts)
    mlflow.set_experiment(name)


def metric_name(*parts):
    """MLflow metric names allow letters, digits and _-./ and spaces only."""
    name = ".".join(str(p).replace("@", "_at_") for p in parts)
    return re.sub(r"[^A-Za-z0-9_\-./ ]", "_", name)


def flatten_report(report):
    """{model: {group: {metric: value}}} -> {"model.group.metric": value}"""
    out = {}
    for model, groups in report.items():
        for group, row in groups.items():
            for metric, value in row.items():
                if isinstance(value, (int, float)) and value == value:  # skip NaN
                    out[metric_name(model, group, metric)] = float(value)
    return out


@contextmanager
def run(experiment, run_name=None, params=None, tags=None):
    """An MLflow run, or a no-op when tracking is off. Yields the run id or None."""
    if not enabled():
        yield None
        return
    mlflow = _mlflow()
    _experiment(mlflow, experiment)
    with mlflow.start_run(run_name=run_name, tags=tags) as active:
        if params:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        yield active.info.run_id


def log_metrics(metrics):
    if enabled():
        import mlflow

        if mlflow.active_run():
            mlflow.log_metrics(metrics)


def log_artifact(path):
    if enabled():
        import mlflow

        if mlflow.active_run():
            mlflow.log_artifact(str(path))


def register_ranker(booster, cutoff, features, eval_window=None, metrics=None):
    """Log the booster to the active run and register it. Returns the version
    number as a string, or None when tracking is off."""
    if not enabled():
        return None
    mlflow = _mlflow()
    import mlflow.lightgbm

    metadata = {"cutoff": cutoff.isoformat(), "features": list(features),
                "best_iteration": int(booster.best_iteration or 0)}
    info = mlflow.lightgbm.log_model(booster, name="ranker", registered_model_name=MODEL_NAME,
                                     metadata=metadata)
    version = str(info.registered_model_version)
    client = mlflow.MlflowClient()
    client.set_model_version_tag(MODEL_NAME, version, "cutoff", cutoff.isoformat())
    if eval_window:
        client.set_model_version_tag(MODEL_NAME, version, "eval_window", eval_window)
    for key, value in (metrics or {}).items():
        client.set_model_version_tag(MODEL_NAME, version, f"eval.{key}", f"{value:.6f}")
    return version


def champion():
    """(version, tags) of the current champion, or None."""
    mlflow = _mlflow()
    client = mlflow.MlflowClient()
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    except mlflow.exceptions.MlflowException:
        return None
    return str(mv.version), dict(mv.tags)


def promote(version, force=False, metric=PROMOTION_METRIC, tolerance=TOLERANCE):
    """Move the champion alias to `version` if it is at least as good as the
    current champion on the same evaluation window. Returns (promoted, reason)."""
    if not enabled() or version is None:
        return False, "tracking is off"
    mlflow = _mlflow()
    client = mlflow.MlflowClient()
    tags = dict(client.get_model_version(MODEL_NAME, version).tags)
    current = champion()
    reason = "no champion yet"
    if current and current[0] != str(version) and not force:
        cur_version, cur_tags = current
        if cur_tags.get("eval_window") != tags.get("eval_window"):
            return False, (f"v{cur_version} was evaluated on {cur_tags.get('eval_window')}, "
                           f"v{version} on {tags.get('eval_window')}; scores are not comparable "
                           "(rerun with --force to promote anyway)")
        key = f"eval.{metric}"
        if key not in tags or key not in cur_tags:
            return False, f"{metric} missing on v{version} or the champion v{cur_version}"
        new, old = float(tags[key]), float(cur_tags[key])
        if new < old - tolerance:
            return False, f"{metric} {new:.4f} is below the champion v{cur_version} ({old:.4f})"
        reason = f"{metric} {new:.4f} vs champion v{cur_version} {old:.4f}"
    elif force:
        reason = "forced"
    client.set_registered_model_alias(MODEL_NAME, ALIAS, str(version))
    return True, reason


def load_ranker(uri=f"models:/{MODEL_NAME}@{ALIAS}"):
    """(booster, cutoff) from the registry, like serving.load_model does from a file."""
    mlflow = _mlflow()
    import mlflow.lightgbm

    booster = mlflow.lightgbm.load_model(uri)
    meta = mlflow.models.get_model_info(uri).metadata or {}
    booster.best_iteration = meta.get("best_iteration") or 0
    return booster, datetime.fromisoformat(meta["cutoff"])


def export_champion(path=None):
    """Write the champion to the file the API reads (data/models/)."""
    from recommenders.serving import SERVING_MODEL, save_model

    booster, cutoff = load_ranker()
    save_model(booster, cutoff, path or SERVING_MODEL)
    return champion()[0], cutoff, path or SERVING_MODEL


def versions():
    client = _mlflow().MlflowClient()
    current = champion()
    rows = []
    for mv in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda m: int(m.version)):
        rows.append((mv.version, mv.tags.get("cutoff", "")[:10], mv.tags.get("eval_window", "-"),
                     mv.tags.get(f"eval.{PROMOTION_METRIC}", "-"),
                     "champion" if current and current[0] == str(mv.version) else ""))
    return rows


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Model registry commands")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("versions", help="list registered ranker versions")
    sub.add_parser("export", help="write the champion to data/models/ for the API")
    p = sub.add_parser("promote", help="make a version the champion (rollback)")
    p.add_argument("version")
    args = parser.parse_args()
    if not enabled():
        raise SystemExit("MLflow is not installed (pip install mlflow) or VITRIN_MLFLOW=0")
    if args.cmd == "versions":
        print(f"{'version':>7}  {'cutoff':10}  {'eval window':16}  {PROMOTION_METRIC:>10}")
        for v, cutoff, window, score, mark in versions():
            print(f"{v:>7}  {cutoff:10}  {window:16}  {score:>10}  {mark}")
    elif args.cmd == "export":
        version, cutoff, path = export_champion()
        print(f"wrote champion v{version} (cutoff {cutoff:%Y-%m-%d}) to {path}")
    elif args.cmd == "promote":
        promoted, reason = promote(args.version, force=True)
        print(f"v{args.version} is now @{ALIAS}" if promoted else reason)


if __name__ == "__main__":
    main()
