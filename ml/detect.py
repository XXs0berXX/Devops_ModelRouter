"""Improvement loop, step 0: is the production router getting worse? Should we retrain?

Reads recent feedback and traffic the same way retrain.py does (Postgres via
DATABASE_URL, or a CSV export) and compares it with the training reference:

  online accuracy   over the last detect.window agent-reviewed messages: an agent
                    correction counts as right only if it equals the predicted route,
                    a thumbs-up as right; thumbs-down without a correction is skipped.
                    Retrain if it falls more than detect.max_accuracy_drop below the
                    production model's baseline (ref_accuracy, tagged at registration:
                    its test-split accuracy), or below detect.min_accuracy (absolute floor).
  below-tau rate    share of recent messages with confidence < tau, vs the reference
  mean confidence   of recent messages, vs the reference

Reference (tau, ref_below_tau_rate, ref_mean_confidence, ref_accuracy): the @production model
version's tags in MLflow, else models/router/meta.json, else --reference FILE.
Both come from train.py (test split predictions, also in reports/reference.csv).

Thresholds are in params.yaml (detect.*). Writes reports/detection.json.
Exit code: 0 = healthy, 10 = retrain needed (retrain.sh runs retrain.py), else error.

  python detect.py                          # on the VM (DATABASE_URL set)
  python detect.py --feedback-csv recent.csv --reference models/router/meta.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import tracking
from common import MODELS, REPORTS, ROUTES, load_params, write_json
from feedback_io import FEEDBACK_SQL, TRAFFIC_SQL, read

EXIT_HEALTHY, EXIT_RETRAIN = 0, 10
REF_KEYS = ("tau", "ref_below_tau_rate", "ref_mean_confidence")
OPTIONAL_REF_KEYS = ("ref_accuracy",)  # models registered before it existed lack it


def reviewed_accuracy(fb: pd.DataFrame, window: int) -> tuple[float | None, int]:
    """Online accuracy over the last `window` agent-reviewed messages."""
    fb = fb.copy()
    corrected = fb["corrected_route"].isin(ROUTES)
    thumbs_up = ~corrected & (fb["thumbs"] == "up")
    fb = fb[corrected | thumbs_up]
    if "created_at" in fb.columns:
        fb = fb.sort_values("created_at", ascending=False)
    fb = fb.head(window)
    if fb.empty:
        return None, 0
    # what is left is corrected or thumbs-up: a correction is right only if it agrees
    right = ~fb["corrected_route"].isin(ROUTES) | (fb["corrected_route"] == fb["predicted_route"])
    return float(right.mean()), len(fb)


def _ref(meta: dict) -> dict:
    out = {k: float(meta[k]) for k in REF_KEYS}
    out |= {k: float(meta[k]) for k in OPTIONAL_REF_KEYS if meta.get(k) not in (None, "")}
    return out


def load_reference(path: str | None, model_name: str) -> dict:
    if path:
        return _ref(json.loads(Path(path).read_text()))
    tags = tracking.alias_tags(model_name, "production")
    if tags and all(k in tags for k in REF_KEYS):
        return _ref(tags) | {"from": "mlflow @production"}
    local = MODELS / "router" / "meta.json"
    if local.exists():
        meta = json.loads(local.read_text())
        if all(k in meta for k in REF_KEYS):
            return _ref(meta) | {"from": str(local)}
    raise SystemExit("no reference: train a model first or pass --reference meta.json")


def decide(fb: pd.DataFrame, traffic: pd.DataFrame, ref: dict, cfg: dict) -> dict:
    acc, n_reviewed = reviewed_accuracy(fb, int(cfg["window"]))
    out = {"n_reviewed": n_reviewed, "online_accuracy": acc, "reasons": []}
    baseline = ref.get("ref_accuracy")
    max_drop = float(cfg.get("max_accuracy_drop", 0.05))
    if baseline is not None:
        out["accuracy_baseline"] = baseline
        if acc is not None:
            out["accuracy_drop"] = round(baseline - acc, 4)
    if acc is not None and n_reviewed >= cfg["min_reviewed"]:
        if baseline is not None and baseline - acc > max_drop:
            out["reasons"].append(
                f"online accuracy {acc:.3f} is {baseline - acc:.3f} below the production "
                f"baseline {baseline:.3f} (max drop {max_drop}) over {n_reviewed} reviewed"
            )
        if acc < cfg["min_accuracy"]:
            out["reasons"].append(
                f"online accuracy {acc:.3f} < {cfg['min_accuracy']} over {n_reviewed} reviewed"
            )

    conf = pd.to_numeric(traffic.get("confidence", pd.Series(dtype=float)), errors="coerce")
    conf = conf.dropna().head(int(cfg["traffic_window"]))
    out["n_traffic"] = len(conf)
    if len(conf) >= cfg["min_traffic"]:
        below = float((conf < ref["tau"]).mean())
        mean_conf = float(conf.mean())
        out.update(
            below_tau_rate=below,
            mean_confidence=mean_conf,
            below_tau_increase=below - ref["ref_below_tau_rate"],
            confidence_drop=ref["ref_mean_confidence"] - mean_conf,
        )
        if out["below_tau_increase"] > cfg["max_below_tau_increase"]:
            out["reasons"].append(
                f"below-tau rate {below:.3f} is {out['below_tau_increase']:+.3f} vs reference "
                f"{ref['ref_below_tau_rate']:.3f} (max +{cfg['max_below_tau_increase']})"
            )
        if out["confidence_drop"] > cfg["max_confidence_drop"]:
            out["reasons"].append(
                f"mean confidence {mean_conf:.3f} is {out['confidence_drop']:.3f} below "
                f"reference {ref['ref_mean_confidence']:.3f} (max {cfg['max_confidence_drop']})"
            )
    out["retrain"] = bool(out["reasons"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feedback-csv", help="CSV export: feedback + traffic columns in one file")
    ap.add_argument("--reference", help="meta.json with tau and ref_* (default: @production)")
    ap.add_argument("--days", type=int, help="look back this many days (default: detect.days)")
    ap.add_argument("--output", default=str(REPORTS / "detection.json"))
    args = ap.parse_args(argv)
    params = load_params()
    cfg = params["detect"]
    since = (datetime.now(UTC) - timedelta(days=args.days or cfg["days"])).isoformat()

    ref = load_reference(args.reference, params["mlflow"]["model_name"])
    try:
        fb = read(FEEDBACK_SQL, {"since": since}, args.feedback_csv)
        if args.feedback_csv and "created_at" in fb.columns:  # SQL filters by date; CSV here
            when = pd.to_datetime(fb["created_at"], utc=True, errors="coerce")
            fb = fb[when > pd.Timestamp(since)]
        traffic = (
            fb
            if args.feedback_csv
            else read(TRAFFIC_SQL, {"since": since, "limit": int(cfg["traffic_window"])}, None)
        )
    except Exception as e:  # noqa: BLE001 - no DB or tables yet: nothing to judge
        if args.feedback_csv:
            raise
        print(f"WARNING: no feedback/traffic read ({type(e).__name__}: {e}); nothing to detect")
        fb = traffic = pd.DataFrame(columns=["predicted_route", "corrected_route", "thumbs"])

    result = {"since": since, "reference": ref, "thresholds": cfg} | decide(fb, traffic, ref, cfg)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_json(Path(args.output), result)
    if result["retrain"]:
        print("RETRAIN: " + "; ".join(result["reasons"]))
        return EXIT_RETRAIN
    acc = result["online_accuracy"]
    print(
        f"healthy: accuracy={'n/a' if acc is None else f'{acc:.3f}'} "
        f"({result['n_reviewed']} reviewed), {result['n_traffic']} traffic rows"
    )
    return EXIT_HEALTHY


if __name__ == "__main__":
    sys.exit(main())
