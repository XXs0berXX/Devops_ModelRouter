"""Evaluate the router on the held-out test set for the quality gate.

Contract with scripts/quality_gate.py (Talha), which runs `python ml/evaluate.py --output X`
and applies the thresholds in ml/quality_gate.yaml. Writes:
    {"model_version": ..., "macro_f1": ..., "production_macro_f1": ... | null,
     "auto_route_precision": ..., ...details}
This script only measures; it does not decide pass/fail.

Which model is evaluated (first match):
  --candidate URI                          local folder or models:/... URI
  ml/models/router                         output of train.py
  otherwise, in CI (or with --build)       builds the data and trains the default candidate
                                           here (about a minute: TF-IDF + LR), so every PR is
                                           gated on the training code as it is in the PR.
Production (for "not worse than Production"): MLflow @production when MLFLOW_TRACKING_URI
is set and reachable, else null.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import model_io
import pandas as pd
from common import MODELS, PROCESSED, REPORTS, load_params, original_text, write_json
from metrics import evaluate


def build_and_train() -> None:
    """Fresh data + the default candidate (CI has no DVC remote or MLflow server)."""
    import collect_banking77
    import collect_bitext
    import collect_cfpb
    import collect_clinc
    import gen_handoff
    import gen_rag_questions
    import label
    import split
    import train
    import validate

    print("no trained model found: building data and training the default candidate")
    collect_banking77.main()
    collect_cfpb.main(["--allow-fail"])
    collect_clinc.main()
    collect_bitext.main()
    gen_rag_questions.main()
    gen_handoff.main()
    label.main()
    validate.main()
    split.main()
    first = load_params()["train"]["candidates"][0]
    train.main(["--only", first])


def score(m: model_io.LoadedModel, df: pd.DataFrame, tau: float) -> dict:
    result = evaluate(df["route"], m.predict_proba(original_text(df)), m.classes, tau)
    result.pop("confusion")
    return result


def production_model(uri: str | None) -> model_io.LoadedModel | None:
    if not uri or uri == "none":
        return None
    try:
        return model_io.load(uri)
    except Exception as e:  # noqa: BLE001 - no server or no production model yet
        print(f"no Production model to compare with ({uri}): {type(e).__name__}: {e}")
        return None


def pipeline_summary(meta: dict) -> dict:
    """Which pipeline produced these numbers: metrics from different pipelines (sources,
    noise, split, LR settings) are only roughly comparable."""
    p = load_params()
    d = p["data"]
    return {
        "candidate": meta.get("candidate"),
        "data_hash": meta.get("data_hash"),
        "sources": {
            "banking77_per_intent": d.get("banking77_per_intent"),
            "clinc_per_intent": d.get("clinc_per_intent"),
            "clinc_oos_n": d.get("clinc_oos_n"),
            "bitext_per_intent": d.get("bitext_per_intent"),
            "cfpb_n": d.get("cfpb_n"),
            "rag_n": d.get("rag_n"),
            "handoff_seeds": "every seed once",
        },
        "augment": {"route_neutral_training_only": True, **(d.get("augment") or {})},
        "split": "stable hash of the original text, feedback -> train only",
        "lr": p["train"].get("lr"),
    }


def run(candidate: model_io.LoadedModel, production: model_io.LoadedModel | None) -> dict:
    test = pd.read_csv(PROCESSED / "test.csv")
    team = pd.read_csv(PROCESSED / "team_test.csv")
    tau = float(candidate.meta.get("tau", 0.7))
    c = score(candidate, test, tau)
    out = {
        "model_version": candidate.version,
        "macro_f1": round(c["macro_f1"], 4),
        "production_macro_f1": None,
        "auto_route_precision": round(c["auto_precision"], 4),
        "tau": tau,
        "coverage": round(c["coverage"], 4),
        "accuracy": round(c["accuracy"], 4),
        "n_test": c["n"],
        "per_route_f1": {k[3:]: round(v, 4) for k, v in c.items() if k.startswith("f1_")},
        "pipeline": pipeline_summary(candidate.meta),
    }
    if production is not None and production.version != candidate.version:
        p = score(production, test, float(production.meta.get("tau", tau)))
        out["production_macro_f1"] = round(p["macro_f1"], 4)
        out["production_model_version"] = production.version
    if len(team):
        out["team_test_macro_f1"] = round(score(candidate, team, tau)["macro_f1"], 4)
        out["n_team_test"] = len(team)
    return out


def main(argv=None) -> int:
    params = load_params()
    default_prod = (
        f"models:/{params['mlflow']['model_name']}@production"
        if os.getenv("MLFLOW_TRACKING_URI")
        else "none"
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", help="local model folder or models:/ URI")
    ap.add_argument("--production", default=default_prod, help="models:/ URI, or none")
    ap.add_argument("--output", default=str(REPORTS / "metrics.json"))
    ap.add_argument("--build", action="store_true", help="build data + train if no model exists")
    args = ap.parse_args(argv)

    local = MODELS / "router"
    if args.candidate is None and not (local / "model.joblib").exists():
        if not (args.build or os.getenv("CI")):
            sys.exit("no model at ml/models/router: run `python train.py` first (or pass --build)")
        build_and_train()
    candidate = model_io.load(args.candidate or str(local))
    metrics = run(candidate, production_model(args.production))
    write_json(Path(args.output), metrics)
    print(
        f"{metrics['model_version']}: macro-F1={metrics['macro_f1']} "
        f"auto-route precision={metrics['auto_route_precision']} (tau={metrics['tau']}, "
        f"coverage={metrics['coverage']:.1%}) production={metrics['production_macro_f1']}"
        f" -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
