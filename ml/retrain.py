"""Improvement loop, step 1: feedback -> new labels -> retrain -> gate -> @challenger.

Runs on the VM in the trainer container (deploy/scripts/retrain.sh retrain), inside the
isolated network: the base data is baked into the image, feedback comes from Postgres,
models go to the MLflow server. Locally it works the same with a CSV export.

  1. read feedback (agent route corrections, thumbs up); mask PII; append the new labels
     to corrections.csv (in ML_STATE_DIR, so they pile up across runs)
  2. label -> validate -> split -> train
  3. evaluate against @production and apply quality_gate.yaml
  4. passed: register as @challenger (gateway runs it in shadow; promote.py decides).
     The very first model also becomes @production, so the gateway has one to load.
     failed: nothing is registered, and this run's labels are taken back out of
     corrections.csv into data/feedback/rejected_<time>.csv for review.

Labels used:
  agent correction           -> corrected_route  (always)
  thumbs up, no correction   -> predicted_route  (only with --use-thumbs-up; weaker signal)
  thumbs down, no correction -> skipped (the right route is unknown)

  python retrain.py                                     # on the VM (DATABASE_URL set)
  python retrain.py --feedback-csv export.csv --use-thumbs-up
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import evaluate
import gate
import label
import model_io
import pandas as pd
import split
import tracking
import train
import validate
from common import (
    CORRECTIONS,
    MODELS,
    PROCESSED,
    REPORTS,
    ROUTES,
    load_gate_config,
    load_params,
    normalize,
    write_json,
)
from feedback_io import FEEDBACK_SQL, mask_pii, read

FEEDBACK_COLUMNS = {"text", "predicted_route", "corrected_route", "thumbs"}


def new_labels(fb: pd.DataFrame, use_thumbs_up: bool) -> tuple[pd.DataFrame, dict]:
    missing = FEEDBACK_COLUMNS - set(fb.columns)
    if missing:
        raise SystemExit(f"feedback is missing columns {sorted(missing)} (see feedback_io.py)")
    corrected = fb["corrected_route"].isin(ROUTES)
    thumbs_up = ~corrected & (fb["thumbs"] == "up") & fb["predicted_route"].isin(ROUTES)
    rows = [fb.loc[corrected, ["text"]].assign(route=fb.loc[corrected, "corrected_route"])]
    if use_thumbs_up:
        rows.append(fb.loc[thumbs_up, ["text"]].assign(route=fb.loc[thumbs_up, "predicted_route"]))
    out = pd.concat(rows, ignore_index=True)
    out["text"] = out["text"].astype(str).map(mask_pii).str.strip()
    out = out[out["text"].str.len() > 0]
    stats = {
        "feedback_rows": len(fb),
        "agent_corrections": int(corrected.sum()),
        "thumbs_up_used": int(thumbs_up.sum()) if use_thumbs_up else 0,
        "thumbs_down_skipped": int((~corrected & (fb["thumbs"] == "down")).sum()),
    }
    return out, stats


def append_corrections(new: pd.DataFrame) -> int:
    if CORRECTIONS.exists() and CORRECTIONS.stat().st_size:
        old = pd.read_csv(CORRECTIONS)
    else:
        old = pd.DataFrame(columns=["text", "route"])
    both = pd.concat([old, new], ignore_index=True)
    both["key"] = both["text"].map(normalize)
    both = both.drop_duplicates("key", keep="last").drop(columns="key")
    CORRECTIONS.parent.mkdir(parents=True, exist_ok=True)
    both.to_csv(CORRECTIONS, index=False)
    return len(both) - len(old)


def reject_labels(new: pd.DataFrame, before: bytes | None) -> Path:
    """Gate failed: take this run's labels back out of corrections.csv (so they cannot
    poison later retrains) and keep them in rejected_<time>.csv for a human to review."""
    if before is None:
        CORRECTIONS.unlink(missing_ok=True)
    else:
        CORRECTIONS.write_bytes(before)
    path = CORRECTIONS.parent / f"rejected_{time.strftime('%Y%m%d-%H%M%S')}.csv"
    new.to_csv(path, index=False)
    print(f"labels from this run moved to {path}; corrections.csv restored")
    return path


def read_feedback(args) -> pd.DataFrame:
    try:
        return read(FEEDBACK_SQL, {"since": args.since}, args.feedback_csv)
    except Exception as e:  # noqa: BLE001 - no DB or no feedback table yet: train on base data
        if args.feedback_csv:
            raise
        print(f"WARNING: no feedback read ({type(e).__name__}: {e}); training on base data only")
        return pd.DataFrame(columns=sorted(FEEDBACK_COLUMNS))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="1970-01-01")
    ap.add_argument("--feedback-csv")
    ap.add_argument("--use-thumbs-up", action="store_true")
    ap.add_argument("--min-new", type=int, default=20, help="skip below this many new labels")
    args = ap.parse_args(argv)
    name = load_params()["mlflow"]["model_name"]

    new, stats = new_labels(read_feedback(args), args.use_thumbs_up)
    before = CORRECTIONS.read_bytes() if CORRECTIONS.exists() else None
    stats["new_unique_labels"] = append_corrections(new)
    has_production = tracking.alias_version(name, "production") is not None
    print(stats, "| production model exists:", has_production)
    if has_production and stats["new_unique_labels"] < args.min_new:
        print(f"only {stats['new_unique_labels']} new labels (< {args.min_new}); not retraining")
        write_json(REPORTS / "retrain.json", {**stats, "retrained": False})
        return 0

    label.main()
    validate.main()
    split.main()
    train.main([])

    candidate = model_io.load(str(MODELS / "router"))
    production = evaluate.production_model(f"models:/{name}@production")
    metrics = evaluate.run(candidate, production)
    failures = gate.check(metrics, load_gate_config())
    result = {**stats, "retrained": True, "metrics": metrics, "gate_failures": failures}

    if failures:
        print("challenger FAILED the gate, not registered:\n  " + "\n  ".join(failures))
        result["rejected_labels"] = str(reject_labels(new, before))
        write_json(REPORTS / "retrain.json", result)
        return 1
    tags = {k: candidate.meta.get(k) for k in train.REGISTER_TAGS} | {
        "test_macro_f1": metrics["macro_f1"],
        "gate": "passed",
    }
    aliases = ["challenger"] if has_production else ["challenger", "production"]
    test_texts = pd.read_csv(PROCESSED / "test.csv")["text"]
    result["registered_version"] = tracking.register(
        candidate.model, name, list(test_texts[:3]), tags, aliases
    )
    write_json(REPORTS / "retrain.json", result)
    if result["registered_version"]:
        print("gate passed; the gateway can now run @challenger in shadow")
    else:
        print("gate passed; model saved locally only (no MLflow)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
