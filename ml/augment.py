"""Route-neutral chat noise for the training data (called by label.py).

Every base row, whatever its route, gets the same chances:
  - affix_rate:  a greeting prefix and/or a polite/urgent suffix
                 (data/seeds/augment.yaml; "" entries mean none)
  - lower_rate:  all lower case
  - drop_punct_rate: punctuation removed (chat without punctuation)

The noise replaces the row's text in place, with no extra copies, so no near-duplicate
can sit on both sides of the train/test split or of a CV fold. Each row's draw is seeded
by (seed, text), so a row is augmented the same way however the other sources change.
Feedback corrections are real messages and are never augmented.

Before this, only the handoff generator added greetings, "please", "asap" or "!!", and
only rag rows were lower-cased without "?". The model learned those as route markers.
"""

from __future__ import annotations

import hashlib
import random
import re

import pandas as pd
import yaml
from common import SEEDS


def load_affixes() -> dict:
    return yaml.safe_load((SEEDS / "augment.yaml").read_text(encoding="utf-8"))


def _rng(seed: int, text: str) -> random.Random:
    h = hashlib.sha256(f"{seed}:augment:{text}".encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def noisy(text: str, rng: random.Random, cfg: dict, affixes: dict) -> str:
    t = text
    if rng.random() < cfg["affix_rate"]:
        t = rng.choice(affixes["prefixes"]) + t + rng.choice(affixes["suffixes"])
    if rng.random() < cfg["lower_rate"]:
        t = t.lower()
    if rng.random() < cfg["drop_punct_rate"]:
        t = re.sub(r"[.,!?']", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t or text


def augment(df: pd.DataFrame, cfg: dict, seed: int, affixes: dict | None = None) -> pd.DataFrame:
    """Same noise probabilities for every route; returns a copy with new text."""
    affixes = affixes or load_affixes()
    out = df.copy()
    out["text"] = [noisy(t, _rng(seed, t), cfg, affixes) for t in df["text"].astype(str)]
    return out
