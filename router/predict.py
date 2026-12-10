"""router.predict(): the route probabilities for one customer message.

The router only scores routes. The gateway applies threshold tau and the policy
(tau lives in the policy YAML, so the bank can change it without retraining).

Where the model comes from, first match wins:
  ROUTER_MODEL_URI   e.g. models:/modelroute-router@production  (MLflow registry)
                     or a local folder with model.joblib + meta.json
  default            ml/models/router  (output of train.py)
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_LOCAL = Path(__file__).resolve().parents[1] / "ml" / "models" / "router"


@dataclass
class RouteScores:
    route: str  # top route: slm | rag | llm | handoff
    confidence: float  # probability of the top route
    probs: dict[str, float] = field(default_factory=dict)
    model_version: str = "unknown"

    def to_dict(self) -> dict:
        return asdict(self)


class Router:
    def __init__(self, model, version: str, meta: dict | None = None):
        self.model = model
        self.version = version
        self.meta = meta or {}
        self.classes = [str(c) for c in model.classes_]

    # ---- loading
    @classmethod
    def load(cls, uri: str | None = None) -> Router:
        uri = uri or os.getenv("ROUTER_MODEL_URI") or str(DEFAULT_LOCAL)
        if uri.startswith("models:/") or uri.startswith("runs:/"):
            return cls._load_mlflow(uri)
        return cls._load_local(Path(uri))

    @classmethod
    def _load_local(cls, path: Path) -> Router:
        import joblib

        meta = json.loads((path / "meta.json").read_text()) if (path / "meta.json").exists() else {}
        return cls(
            joblib.load(path / "model.joblib"), meta.get("version", f"local:{path.name}"), meta
        )

    @classmethod
    def _load_mlflow(cls, uri: str) -> Router:
        import mlflow.sklearn
        from mlflow import MlflowClient

        model = mlflow.sklearn.load_model(uri)
        version, meta = uri, {}
        if uri.startswith("models:/") and "@" in uri:
            name, alias = uri[len("models:/") :].split("@", 1)
            mv = MlflowClient().get_model_version_by_alias(name, alias)
            version = f"{name}:v{mv.version}"
            meta = dict(mv.tags or {})
        return cls(model, version, meta)

    # ---- inference
    def predict_batch(self, texts: list[str]) -> list[RouteScores]:
        proba = self.model.predict_proba(list(texts))
        out = []
        for row in proba:
            probs = {c: round(float(p), 4) for c, p in zip(self.classes, row, strict=True)}
            top = max(probs, key=probs.get)
            out.append(RouteScores(top, probs[top], probs, self.version))
        return out

    def predict(self, text: str) -> RouteScores:
        return self.predict_batch([text])[0]


_router: Router | None = None
_lock = threading.Lock()


def get_router() -> Router:
    global _router
    if _router is None:
        with _lock:
            if _router is None:
                _router = Router.load()
    return _router


def reload(uri: str | None = None) -> Router:
    """Swap in a new model (e.g. after promotion) without restarting the gateway."""
    global _router
    new = Router.load(uri)
    with _lock:
        _router = new
    return new


def predict(text: str) -> RouteScores:
    return get_router().predict(text)
