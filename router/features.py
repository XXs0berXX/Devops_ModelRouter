"""Custom sklearn transformers. They live in the router package (not ml/) so a
pickled pipeline can be loaded by the gateway, which only installs `router`."""

from __future__ import annotations

import os

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# Training only (ml/train.py sets ROUTER_EMBED_CACHE=1): cross-validation clones the
# embedder many times and would re-encode the same texts ~30 times. Off in the gateway,
# where every message is new and an unbounded cache would only grow.
_CACHE_ENV = "ROUTER_EMBED_CACHE"
_MODELS: dict = {}
_VECTORS: dict = {}


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """Sentence-transformers embeddings as an sklearn step (model loaded lazily)."""

    # English-only router for now: all-MiniLM-L6-v2 (~90 MB). For Roman Urdu, use
    # sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (~470 MB) instead.
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 16,
    ):
        self.model_name = model_name
        self.batch_size = batch_size

    def _model(self):
        if getattr(self, "_st", None) is None:
            cached = _MODELS.get(self.model_name) if os.getenv(_CACHE_ENV) == "1" else None
            if cached is None:
                from sentence_transformers import SentenceTransformer

                cached = SentenceTransformer(self.model_name, device="cpu")
                if os.getenv(_CACHE_ENV) == "1":
                    _MODELS[self.model_name] = cached
            self._st = cached
        return self._st

    def _encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model().encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = [str(t) for t in X]
        if os.getenv(_CACHE_ENV) != "1":
            return self._encode(texts)
        key = self.model_name
        missing = list(dict.fromkeys(t for t in texts if (key, t) not in _VECTORS))
        if missing:
            for t, v in zip(missing, self._encode(missing), strict=True):
                _VECTORS[(key, t)] = v
        return np.stack([_VECTORS[(key, t)] for t in texts])

    def __getstate__(self):  # never pickle the heavy model itself
        state = self.__dict__.copy()
        state.pop("_st", None)
        return state
