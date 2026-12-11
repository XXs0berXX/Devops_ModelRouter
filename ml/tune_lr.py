"""Tune the LogisticRegression of the deployed TF-IDF candidate by 5-fold CV.

Grid: C in {1, 2, 5, 10} x class_weight in {balanced, None} (--C / --class-weight to
extend it; the first run's best, C = 10, was the grid edge, so C 20 and 50 were tried too).
Same CV as train.py
(train+val, fits on augmented text, scores held-out folds on the original text), each
setting logged as an MLflow run. Picks the best CV macro-F1; never looks at test or team.
Write the winner into params.yaml (train.lr) to use it.

  cd ml && python tune_lr.py            # prints the table and the pick
"""

from __future__ import annotations

import argparse
import itertools
import sys

import pandas as pd
import tracking
import train
from common import PROCESSED, REPORTS, ensure_dirs, load_params, set_seed, write_json
from sklearn.pipeline import Pipeline

GRID_C = (1.0, 2.0, 5.0, 10.0)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", default=None, help="default: first deployable candidate")
    ap.add_argument("--C", nargs="+", type=float, default=list(GRID_C), dest="grid_c")
    ap.add_argument(
        "--class-weight", nargs="+", default=["balanced", "none"], choices=["balanced", "none"]
    )
    ap.add_argument("--output", default="lr_tuning.json", help="file name in reports/")
    args = ap.parse_args(argv)
    ensure_dirs()
    params = load_params()
    tp, seed = params["train"], params["seed"]
    set_seed(seed)
    name = args.candidate or tp["candidates"][0]
    folds = int(tp.get("cv_folds", 5))
    target = float(tp["target_precision"]) + float(tp.get("tau_margin", 0.01))
    trainval = pd.concat(
        [pd.read_csv(PROCESSED / "train.csv"), pd.read_csv(PROCESSED / "val.csv")],
        ignore_index=True,
    )
    features = train.build(name, seed)[0].steps[0]
    tracking.set_experiment(params["mlflow"]["experiment"] + "-lr-tuning")
    rows = []
    grid_cw = [None if w == "none" else w for w in args.class_weight]
    for c, cw in itertools.product(args.grid_c, grid_cw):
        model = Pipeline([features, ("clf", train._lr(seed, C=c, class_weight=cw))])
        with tracking.start_run(run_name=f"{name} C={c} class_weight={cw}"):
            tracking.log_params({"candidate": name, "C": c, "class_weight": str(cw)})
            _, m = train.oof_scores(
                model, trainval, folds, seed, target, tp["min_tau"], tp.get("n_jobs", 4)
            )
            tracking.log_metrics(
                {k: m[k] for k in ("macro_f1", "tau", "coverage", "auto_precision")},
                prefix="cv_",
            )
        rows.append(
            {
                "C": c,
                "class_weight": str(cw),
                "cv_macro_f1": round(m["macro_f1"], 4),
                "tau": m["tau"],
                "coverage": round(m["coverage"], 4),
                "auto_precision": round(m["auto_precision"], 4),
            }
        )
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
    best = table.iloc[0].to_dict()
    print(table.to_string(index=False))
    print(f"best by CV macro-F1: C={best['C']} class_weight={best['class_weight']}")
    write_json(REPORTS / args.output, {"candidate": name, "grid": rows, "best": best})
    return best


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
