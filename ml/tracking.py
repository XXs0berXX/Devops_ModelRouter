"""Thin MLflow wrapper. If mlflow is not installed (e.g. a quick laptop run), runs are
written as JSON to reports/runs/ instead, so the pipeline still works.
Without MLFLOW_TRACKING_URI, MLflow logs to ./mlruns (open it with `mlflow ui`).
On the VM the trainer uses the team server: MLFLOW_TRACKING_URI=http://mlflow:5000.
"""

from __future__ import annotations

import contextlib
import json
import time

from common import REPORTS

try:
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient

    HAVE_MLFLOW = True
except ImportError:  # pragma: no cover
    HAVE_MLFLOW = False


class _LocalRun:
    def __init__(self, name: str):
        self.data = {"name": name, "params": {}, "metrics": {}, "tags": {}, "artifacts": []}
        self.path = REPORTS / "runs" / f"{int(time.time() * 1000)}_{name}.json"

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))


_current: _LocalRun | None = None


def set_experiment(name: str) -> None:
    if HAVE_MLFLOW:
        mlflow.set_experiment(name)


@contextlib.contextmanager
def start_run(run_name: str):
    global _current
    if HAVE_MLFLOW:
        with mlflow.start_run(run_name=run_name) as run:
            yield run.info.run_id
    else:
        prev, _current = _current, _LocalRun(run_name)
        try:
            yield None
        finally:
            _current.save()
            _current = prev


def log_params(p: dict) -> None:
    if HAVE_MLFLOW:
        mlflow.log_params(p)
    elif _current:
        _current.data["params"].update(p)


def log_metrics(m: dict, prefix: str = "") -> None:
    m = {f"{prefix}{k}": float(v) for k, v in m.items() if isinstance(v, int | float)}
    if HAVE_MLFLOW:
        mlflow.log_metrics(m)
    elif _current:
        _current.data["metrics"].update(m)


def log_artifact(path) -> None:
    if HAVE_MLFLOW:
        mlflow.log_artifact(str(path))
    elif _current:
        _current.data["artifacts"].append(str(path))


def alias_version(model_name: str, alias: str) -> str | None:
    """Registered version behind an alias, or None (no MLflow, no server, no alias)."""
    if not HAVE_MLFLOW:
        return None
    try:
        return str(MlflowClient().get_model_version_by_alias(model_name, alias).version)
    except Exception:  # noqa: BLE001 - any MLflow error means "not available"
        return None


def register(model, model_name: str, input_example: list[str], tags: dict, aliases: list[str]):
    """Log the sklearn pipeline in a new run, register it, tag it and set aliases."""
    if not HAVE_MLFLOW:
        print("mlflow not installed: model not registered")
        return None
    with mlflow.start_run(run_name="register"):
        kw = {"input_example": input_example, "registered_model_name": model_name}
        try:  # MLflow 3.x
            info = mlflow.sklearn.log_model(model, name="router", **kw)
        except TypeError:  # MLflow 2.x
            info = mlflow.sklearn.log_model(model, artifact_path="router", **kw)
    client = MlflowClient()
    version = getattr(info, "registered_model_version", None)
    if version is None:
        versions = client.search_model_versions(f"name='{model_name}'")
        version = max(int(v.version) for v in versions)
    version = str(version)
    for k, v in tags.items():
        client.set_model_version_tag(model_name, version, k, str(v))
    for a in aliases:
        client.set_registered_model_alias(model_name, a, version)
    print(f"registered {model_name} v{version} as {', '.join('@' + a for a in aliases)}")
    return version
