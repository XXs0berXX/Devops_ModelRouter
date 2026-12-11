"""router.predict(): the route probabilities for one customer message.

Implements the router contract in docs/contracts.md §2: RouterModel.predict(message)
returns a RouterPrediction {route, confidence, scores, model_version}, where scores has
all five route labels. "vision" is always 0.0: photos go to vision by the gateway's hard
rule (has_image), never by the text model.

The router only scores routes. The gateway applies the confidence threshold and the
policy (the threshold lives in the policy YAML, so the bank can change it without
retraining).

Where the model comes from, first match wins:
  ROUTER_MODEL_URI   e.g. models:/modelroute-router@production  (MLflow registry)
                     or a local folder with model.joblib + meta.json
  default            ml/models/router  (output of train.py)
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_LOCAL = Path(__file__).resolve().parents[1] / "ml" / "models" / "router"

# Route labels from docs/contracts.md, in its order. The text model scores the four
# text routes; "vision" is decided by the gateway's has_image hard rule.
LABELS = ("slm", "rag", "llm", "vision", "handoff")


def full_scores(scores: dict[str, float]) -> dict[str, float]:
    """All five contract labels, in contract order; labels the model lacks get 0.0."""
    return {label: float(scores.get(label, 0.0)) for label in LABELS}


@dataclass
class RouterPrediction:
    route: str  # top route: slm | rag | llm | handoff (never vision)
    confidence: float  # probability of the top route
    scores: dict[str, float] = field(default_factory=dict)  # all five labels
    model_version: str = "unknown"

    @property
    def probs(self) -> dict[str, float]:
        """Deprecated alias of scores (the name before docs/contracts.md)."""
        return self.scores

    def to_dict(self) -> dict:
        """The RouterPrediction JSON from docs/contracts.md §2."""
        return {
            "route": self.route,
            "confidence": self.confidence,
            "scores": dict(self.scores),
            "model_version": self.model_version,
        }


RouteScores = RouterPrediction  # deprecated alias, kept for existing callers


class RouterModel:
    def __init__(self, model, version: str, meta: dict | None = None):
        self.model = model
        self.version = version
        self.meta = meta or {}
        self.classes = [str(c) for c in model.classes_]

    @property
    def tau(self) -> float | None:
        """The model's auto-route threshold (meta.json, or the MLflow version tag "tau").
        The gateway uses max(policy confidence_threshold, tau): docs/contracts.md §7."""
        t = self.meta.get("tau")
        return float(t) if t not in (None, "") else None

    # ---- loading
    @classmethod
    def load(cls, uri: str | None = None) -> RouterModel:
        uri = uri or os.getenv("ROUTER_MODEL_URI") or str(DEFAULT_LOCAL)
        if uri.startswith("models:/") or uri.startswith("runs:/"):
            return cls._load_mlflow(uri)
        return cls._load_local(Path(uri))

    @classmethod
    def _load_local(cls, path: Path) -> RouterModel:
        import joblib

        meta = json.loads((path / "meta.json").read_text()) if (path / "meta.json").exists() else {}
        return cls(
            joblib.load(path / "model.joblib"), meta.get("version", f"local:{path.name}"), meta
        )

    @classmethod
    def _load_mlflow(cls, uri: str) -> RouterModel:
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
    def predict_batch(self, messages: list[str]) -> list[RouterPrediction]:
        proba = self.model.predict_proba(list(messages))
        out = []
        for row in proba:
            text_scores = {c: round(float(p), 4) for c, p in zip(self.classes, row, strict=True)}
            top = max(text_scores, key=text_scores.get)
            out.append(
                RouterPrediction(top, text_scores[top], full_scores(text_scores), self.version)
            )
        return out

    def predict(self, message: str) -> RouterPrediction:
        return self.predict_batch([message])[0]


Router = RouterModel  # deprecated alias, kept for existing callers

_router: RouterModel | None = None
_lock = threading.Lock()


def get_router() -> RouterModel:
    global _router
    if _router is None:
        with _lock:
            if _router is None:
                _router = RouterModel.load()
    return _router


def reload(uri: str | None = None) -> RouterModel:
    """Swap in a new model (e.g. after promotion) without restarting the gateway."""
    global _router
    new = RouterModel.load(uri)
    with _lock:
        _router = new
    return new


def predict(message: str) -> RouterPrediction:
    return get_router().predict(message)
