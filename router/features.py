"""Custom sklearn transformers. They live in the router package (not ml/) so a
pickled pipeline can be loaded by the gateway, which only installs `router`."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """Sentence-transformers embeddings as an sklearn step (model loaded lazily)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        batch_size: int = 64,
    ):
        self.model_name = model_name
        self.batch_size = batch_size

    def _model(self):
        if getattr(self, "_st", None) is None:
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(self.model_name)
        return self._st

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(
            self._model().encode(
                list(X),
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )

    def __getstate__(self):  # never pickle the heavy model itself
        state = self.__dict__.copy()
        state.pop("_st", None)
        return state
