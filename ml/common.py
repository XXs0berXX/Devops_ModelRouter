"""Shared paths, params and helpers for the ML pipeline.

Two kinds of files:
  inputs  (ml/data: seeds, team test set, raw + interim base data)   baked into the trainer image
  state   (labelled data, splits, models, reports, feedback corrections)
          under ML_STATE_DIR; defaults to ml/ itself, and /data in the trainer container
"""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

import numpy as np
import yaml

# Text routes the router predicts. "vision" is NOT here: photos always go to the
# vision backend by input type, so the text router never has to guess it.
ROUTES = ["slm", "rag", "llm", "handoff"]

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
DATA = ML_DIR / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
SEEDS = DATA / "seeds"
TEAM = DATA / "team"

STATE = Path(os.getenv("ML_STATE_DIR", str(ML_DIR)))
LABELLED = STATE / "data" / "labelled.csv"
PROCESSED = STATE / "data" / "processed"
CORRECTIONS = STATE / "data" / "feedback" / "corrections.csv"
MODELS = STATE / "models"
REPORTS = STATE / "reports"


def load_params() -> dict:
    with open(ML_DIR / "params.yaml") as f:
        return yaml.safe_load(f)


def load_gate_config() -> dict:
    with open(ML_DIR / "quality_gate.yaml") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def normalize(text: str) -> str:
    """Key for de-duplication and leakage checks (not used as model input)."""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def ensure_dirs() -> None:
    for d in (RAW, INTERIM, LABELLED.parent, PROCESSED, CORRECTIONS.parent, MODELS, REPORTS):
        d.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
