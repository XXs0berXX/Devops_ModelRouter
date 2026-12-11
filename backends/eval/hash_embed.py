"""Offline stand-in for Ollama embeddings: hashed bag of words + bigrams.

Only for tests and for checking the RAG pipeline without Ollama. It measures lexical
overlap, not meaning, so real retrieval numbers must come from nomic-embed-text.
"""

from __future__ import annotations

import hashlib
import math
import re

from backends.ollama import OllamaClient

DIM = 512
STOP = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "do",
    "does",
    "i",
    "my",
    "me",
    "you",
    "your",
    "of",
    "to",
    "in",
    "on",
    "for",
    "and",
    "or",
    "can",
    "what",
    "how",
}


def hash_embed(text: str, dim: int = DIM) -> list[float]:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]
    feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
    vec = [0.0] * dim
    for f in feats:
        h = int(hashlib.md5(f.encode(), usedforsecurity=False).hexdigest(), 16)
        vec[h % dim] += 1.0 if (h >> 20) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class HashEmbedOllama(OllamaClient):
    """OllamaClient whose embed() is local; chat() still goes to Ollama if called."""

    def __init__(self, base_url: str = "http://unused", **kw) -> None:
        super().__init__(base_url, **kw)

    async def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        return [hash_embed(t) for t in texts]
