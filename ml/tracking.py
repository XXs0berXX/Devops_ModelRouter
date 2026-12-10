"""Thin MLflow wrapper. If mlflow is not installed (e.g. a quick laptop run), runs are
written as JSON to reports/runs/ instead, so the pipeline still works.
Without MLFLOW_TRACKING_URI, MLflow logs to ./mlruns (open it with `mlflow ui`).
On the VM the trainer uses the team server: MLFLOW_TRACKING_URI=http://mlflow:5000.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import subprocess
import time

import yaml
from common import ML_DIR, REPORTS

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


def _git_commit() -> str:
    """GIT_COMMIT (set in the trainer container: the image tag is the commit), else git."""
    sha = os.getenv("GIT_COMMIT")
    if sha:
        return sha
    try:
        git = ["git", "-C", str(ML_DIR)]
        sha = subprocess.run(  # noqa: S603 - fixed arguments
            [*git, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
        dirty = subprocess.run(  # noqa: S603 - fixed arguments
            [*git, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _dvc_data_hash() -> str:
    """md5 that dvc.lock records for data/processed (the split stage), or 'none'."""
    lock = ML_DIR / "dvc.lock"
    if not lock.exists():
        return "none"
    stages = (yaml.safe_load(lock.read_text()) or {}).get("stages", {})
    for out in stages.get("split", {}).get("outs", []):
        if out.get("path") == "data/processed":
            return str(out.get("md5", "none"))
    return "none"


@functools.cache
def run_tags() -> dict:
    """Provenance on every run and registered version: code commit + DVC data version."""
    return {"git_commit": _git_commit(), "dvc_lock_data_hash": _dvc_data_hash()}


def set_experiment(name: str) -> None:
    if HAVE_MLFLOW:
        mlflow.set_experiment(name)


@contextlib.contextmanager
def start_run(run_name: str):
    global _current
    if HAVE_MLFLOW:
        with mlflow.start_run(run_name=run_name, tags=run_tags()) as run:
            yield run.info.run_id
    else:
        prev, _current = _current, _LocalRun(run_name)
        _current.data["tags"].update(run_tags())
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


def alias_tags(model_name: str, alias: str) -> dict | None:
    """Tags of the registered version behind an alias, or None if unavailable."""
    if not HAVE_MLFLOW:
        return None
    try:
        return dict(MlflowClient().get_model_version_by_alias(model_name, alias).tags)
    except Exception:  # noqa: BLE001 - any MLflow error means "not available"
        return None


def register(model, model_name: str, input_example: list[str], tags: dict, aliases: list[str]):
    """Log the sklearn pipeline in a new run, register it, tag it and set aliases."""
    if not HAVE_MLFLOW:
        print("mlflow not installed: model not registered")
        return None
    import numpy as np
    from mlflow.models import infer_signature

    tags = {**run_tags(), **tags}
    # A 1-D string array, not a list: MLflow turns a list into a DataFrame, and the TF-IDF
    # pipeline would then iterate over its column names (signature inference failed).
    example = np.array(input_example, dtype=object)
    signature = infer_signature(example, model.predict(example))
    with mlflow.start_run(run_name="register", tags=run_tags()):
        kw = {
            "input_example": example,
            "signature": signature,
            "registered_model_name": model_name,
        }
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
