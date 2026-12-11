"""Load a router model for evaluation: a local folder (model.joblib + meta.json)
or an MLflow URI such as models:/modelroute-router@production.

The gateway uses the `router` package instead; this copy keeps the trainer image
self-contained (its Docker build context is ml/ only)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class LoadedModel:
    model: object
    version: str
    meta: dict = field(default_factory=dict)

    @property
    def classes(self) -> list[str]:
        return [str(c) for c in self.model.classes_]

    def predict_proba(self, texts) -> np.ndarray:
        return np.asarray(self.model.predict_proba(list(texts)))


def load(uri: str) -> LoadedModel:
    if uri.startswith(("models:/", "runs:/")):
        import mlflow.sklearn
        from mlflow import MlflowClient

        model = mlflow.sklearn.load_model(uri)
        version, meta = uri, {}
        if uri.startswith("models:/") and "@" in uri:
            name, alias = uri[len("models:/") :].split("@", 1)
            mv = MlflowClient().get_model_version_by_alias(name, alias)
            version, meta = f"{name}:v{mv.version}", dict(mv.tags or {})
        return LoadedModel(model, version, meta)

    import joblib

    path = Path(uri)
    meta_path = path / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return LoadedModel(joblib.load(path / "model.joblib"), meta.get("version", str(path)), meta)
