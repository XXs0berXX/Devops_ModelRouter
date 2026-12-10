"""Improvement loop, step 1: feedback -> new labels -> retrain -> gate -> @challenger.

Runs on the VM in the trainer container (deploy/scripts/retrain.sh retrain), inside the
isolated network: the base data is baked into the image, feedback comes from Postgres,
models go to the MLflow server. Locally it works the same with a CSV export.

  1. read feedback (agent route corrections, thumbs up); mask PII
  2. screen: a label that disagrees with what @production would have auto-routed (a
     different route with confidence >= production's tau; retrain.screen_confidence)
     goes to data/feedback/review_<time>.csv for a second human check instead of
     training; the rest is appended to corrections.csv
     (in ML_STATE_DIR, so labels pile up across runs). --min-new counts labels no
     passed model has trained on yet (data/feedback/trained.json), so a run skipped
     below the threshold carries its labels over to the next one.
     Second check: a reviewer fills the review file's "decision" column (confirm /
     reject) and passes it back with --confirmed-review: confirmed labels skip screening
     (a second human already checked them), rejected ones are discarded, rows without a
     decision stay out. --screen-only screens and writes the review file, nothing else.
  3. label -> validate -> split -> train
  4. evaluate against @production and apply quality_gate.yaml, plus a behaviour check:
     by live outcome, the challenger must (a) still get right every behaviour.py case
     @production auto-routes correctly and (b) not auto-route wrongly a case @production
     gets right or would clarify (cases both would clarify do not count)
  5. passed: register as @challenger (gateway runs it in shadow; promote.py decides).
     The very first model also becomes @production, so the gateway has one to load.
     failed: nothing is registered, and the batch it trained on (every label not yet
     in a passed model) is taken back out of corrections.csv into
     data/feedback/rejected_<time>.csv for review.

Labels used:
  agent correction           -> corrected_route  (always)
  thumbs up, no correction   -> predicted_route  (only with --use-thumbs-up; weaker signal)
  thumbs down, no correction -> skipped (the right route is unknown)

  python retrain.py                                     # on the VM (DATABASE_URL set)
  python retrain.py --feedback-csv export.csv --use-thumbs-up
  python retrain.py --no-feedback                # first model, base data only
  python retrain.py --feedback-csv export.csv --screen-only        # -> review_<time>.csv
  python retrain.py --feedback-csv export.csv --confirmed-review reviewed.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import evaluate
import gate
import label
import model_io
import numpy as np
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
STAMP = time.strftime("%Y%m%d-%H%M%S")  # one per run: review_ and rejected_ files match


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


REVIEW_DECISIONS = ("confirm", "reject")


def apply_review(
    new: pd.DataFrame, reviewed: pd.DataFrame | None
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Second human check of held labels. Returns (labels still to screen, confirmed
    labels that skip screening, counts). Rows of `new` that the review covers are taken
    out of screening: confirmed ones come back as `confirmed` (the route in the review
    file, which the reviewer may have changed), rejected ones are discarded, and reviewed
    rows without a decision stay out until someone decides."""
    empty = new.iloc[0:0]
    if reviewed is None:
        return new, empty, {}
    if "decision" not in reviewed.columns:
        raise SystemExit("review file has no 'decision' column (confirm / reject per row)")
    rv = reviewed.copy()
    rv["decision"] = rv["decision"].fillna("").astype(str).str.strip().str.lower()
    bad = sorted(set(rv["decision"]) - {*REVIEW_DECISIONS, ""})
    if bad:
        raise SystemExit(f"review decisions must be confirm/reject, got {bad}")
    rv["text"] = rv["text"].astype(str).map(mask_pii).str.strip()
    rv = rv[rv["route"].isin(ROUTES)]
    keys = new["text"].map(normalize)
    reviewed_keys = set(rv["text"].map(normalize))
    confirmed = rv[rv["decision"] == "confirm"][["text", "route"]]
    counts = {
        "review_confirmed": len(confirmed),
        "review_rejected": int((rv["decision"] == "reject").sum()),
        "review_pending": int((rv["decision"] == "").sum()),
    }
    return new[~keys.isin(reviewed_keys)], confirmed.reset_index(drop=True), counts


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


def screen_threshold(setting, production: model_io.LoadedModel | None) -> float | None:
    """retrain.screen_confidence: "tau" = production's own tau (hold what production would
    have auto-routed elsewhere; same principle as behaviour rule (b)), a number = fixed,
    null = screening off."""
    if production is None or setting is None:
        return None
    if str(setting).lower() == "tau":
        tau = production.meta.get("tau")
        if tau in (None, ""):
            raise ValueError(f"{production.version}: no tau tag to screen with")
        return float(tau)
    return float(setting)


def screen_labels(
    new: pd.DataFrame, production: model_io.LoadedModel | None, min_confidence: float | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split new labels into (train on these, hold for review). Held: @production routes the
    message elsewhere with confidence >= min_confidence, i.e. it would have auto-routed it
    differently. Either the agent slipped or production is confidently wrong; one more
    human look decides, not the next retrain."""
    if production is None or min_confidence is None or new.empty:
        return new, new.iloc[0:0]
    proba = production.predict_proba(new["text"])
    pred = np.asarray(production.classes)[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    held = (conf >= min_confidence) & (pred != new["route"].to_numpy())
    review = new[held].assign(
        production_route=pred[held], production_confidence=np.round(conf[held], 3)
    )
    return new[~held], review


TRAINED = CORRECTIONS.parent / "trained.json"  # correction labels the last passed model used


def _corrections() -> pd.DataFrame:
    if CORRECTIONS.exists() and CORRECTIONS.stat().st_size:
        return pd.read_csv(CORRECTIONS)
    return pd.DataFrame(columns=["text", "route"])


def _trained_keys() -> set[str]:
    if not TRAINED.exists():
        return set()
    return set(json.loads(TRAINED.read_text(encoding="utf-8"))["keys"])


def untrained_labels() -> pd.DataFrame:
    """Correction labels no passed model has trained on yet: this run's new ones plus any
    a skipped run (below --min-new) left in corrections.csv. --min-new counts these, so
    labels cannot pile up below the threshold forever."""
    corr = _corrections()
    return corr[~corr["text"].map(normalize).isin(_trained_keys())]


def mark_trained() -> int:
    """Gate passed: every label in corrections.csv is now in a model."""
    keys = sorted(set(_corrections()["text"].map(normalize)))
    digest = hashlib.sha256("\n".join(keys).encode()).hexdigest()
    TRAINED.parent.mkdir(parents=True, exist_ok=True)
    write_json(TRAINED, {"rows": len(keys), "sha256": digest, "keys": keys})
    return len(keys)


def reject_labels(batch: pd.DataFrame) -> Path:
    """Gate failed: take the batch the candidate trained on (all untrained labels) back
    out of corrections.csv, so it cannot poison later retrains, and keep it in
    rejected_<time>.csv for a human to review. Labels already in a passed model stay."""
    corr = _corrections()
    keep = corr[~corr["text"].map(normalize).isin(set(batch["text"].map(normalize)))]
    if keep.empty:
        CORRECTIONS.unlink(missing_ok=True)
    else:
        keep.to_csv(CORRECTIONS, index=False)
    path = CORRECTIONS.parent / f"rejected_{STAMP}.csv"
    batch.to_csv(path, index=False)
    print(f"{len(batch)} untrained label(s) moved to {path}; corrections.csv keeps {len(keep)}")
    return path


def read_feedback(args) -> pd.DataFrame:
    if args.no_feedback:  # the first model: base data only, on purpose
        return pd.DataFrame(columns=sorted(FEEDBACK_COLUMNS))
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
    ap.add_argument(
        "--no-feedback", action="store_true", help="base data only (first model), no warning"
    )
    ap.add_argument(
        "--min-new",
        type=int,
        default=20,
        help="skip below this many labels not yet trained on (incl. earlier skipped runs')",
    )
    ap.add_argument(
        "--confirmed-review",
        help="a review_<time>.csv with a decision column (confirm/reject) filled by a reviewer",
    )
    ap.add_argument(
        "--screen-only", action="store_true", help="screen and write the review file only"
    )
    args = ap.parse_args(argv)
    params = load_params()
    name = params["mlflow"]["model_name"]
    has_production = tracking.alias_version(name, "production") is not None
    production = evaluate.production_model(f"models:/{name}@production") if has_production else None

    new, stats = new_labels(read_feedback(args), args.use_thumbs_up)
    reviewed = pd.read_csv(args.confirmed_review) if args.confirmed_review else None
    new, confirmed, review_counts = apply_review(new, reviewed)
    stats.update(review_counts)
    threshold = screen_threshold(params.get("retrain", {}).get("screen_confidence"), production)
    new, review = screen_labels(new, production, threshold)
    stats["screen_threshold"] = threshold
    stats["held_for_review"] = len(review)
    if len(review):
        path = CORRECTIONS.parent / f"review_{STAMP}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        review.to_csv(path, index=False)
        stats["review_file"] = str(path)
        print(
            f"{len(review)} labels disagree with what @production would auto-route "
            f"(confidence >= {threshold}) -> {path}"
        )
    if args.screen_only:
        print(stats, "| screen only: nothing trained or appended")
        write_json(REPORTS / "retrain.json", {**stats, "retrained": False, "screen_only": True})
        return 0
    new = pd.concat([new, confirmed], ignore_index=True)  # confirmed: second check passed
    stats["new_unique_labels"] = append_corrections(new)
    batch = untrained_labels()
    stats["untrained_labels"] = len(batch)
    print(stats, "| production model exists:", has_production)
    if has_production and len(batch) < args.min_new:
        print(
            f"only {len(batch)} label(s) not yet trained on (< {args.min_new}); not retraining."
            " They stay in corrections.csv and count towards the next run."
        )
        write_json(REPORTS / "retrain.json", {**stats, "retrained": False})
        return 0

    label.main()
    validate.main()
    split.main()
    train.main([])

    candidate = model_io.load(str(MODELS / "router"))
    metrics = evaluate.run(candidate, production)
    failures = gate.check(metrics, load_gate_config())
    beh = gate.behaviour_regressions(candidate, production)
    lost = beh["regressions"]
    if beh["lost_confident"]:
        failures.append(
            f"behaviour (a): {len(beh['lost_confident'])} of {beh['counted_confident']} "
            f"case(s) @production auto-routes correctly now go wrong, "
            f"e.g. {beh['lost_confident'][:3]}"
        )
    if beh["new_confident_errors"]:
        failures.append(
            f"behaviour (b): {len(beh['new_confident_errors'])} of {beh['counted_unclear']} "
            f"case(s) @production gets right or clarifies would now be auto-routed wrongly, "
            f"e.g. {beh['new_confident_errors'][:3]}"
        )
    result = {
        **stats,
        "retrained": True,
        "metrics": metrics,
        "behaviour_regressions": lost,
        "behaviour_lost_confident": beh["lost_confident"],
        "behaviour_new_confident_errors": beh["new_confident_errors"],
        "behaviour_counts": {
            "a_lost_confident": len(beh["lost_confident"]),
            "a_cases_counted": beh["counted_confident"],
            "b_new_confident_errors": len(beh["new_confident_errors"]),
            "b_cases_counted": beh["counted_unclear"],
        },
        "gate_failures": failures,
    }

    if failures:
        print("challenger FAILED the gate, not registered:\n  " + "\n  ".join(failures))
        result["rejected_labels"] = str(reject_labels(batch))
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
    result["trained_labels"] = mark_trained()
    write_json(REPORTS / "retrain.json", result)
    if result["registered_version"]:
        print("gate passed; the gateway can now run @challenger in shadow")
    else:
        print("gate passed; model saved locally only (no MLflow)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
