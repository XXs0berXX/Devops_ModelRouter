"""Decide which optional public sources to keep, by 5-fold cross-validation.

Uses ONLY the training data (data/processed/train.csv + val.csv): never the test split and
never the team test set. Run it after label/split with every optional source switched on.

For each variant (base, base + one source, base + all optional sources) and each deployable
candidate, 5 stratified folds: the model trains on the fold's training rows whose source is
in the variant, and is scored on ALL of the fold's held-out rows. Every variant is therefore
measured on the same rows, including phrasings from sources it did not train on.

Rule: keep the variant with the highest out-of-fold macro-F1 on all rows, provided its
macro-F1 on the base rows (Banking77 + generated) is at most `max_base_drop` below the
base-only variant. Each (variant, candidate) is one MLflow run.
Output: reports/source_selection.json

  python select_sources.py
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd
import tracking
from common import (
    PROCESSED,
    REPORTS,
    ensure_dirs,
    load_params,
    original_text,
    set_seed,
    write_json,
)
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from train import build

OPTIONAL = {"clinc150": "clinc_per_intent/clinc_oos_n", "bitext": "bitext_per_intent"}


def _macro(y, p, labels) -> float:
    return float(f1_score(y, p, labels=labels, average="macro", zero_division=0))


def oof_predictions(df: pd.DataFrame, sources: set[str], candidate: str, seed: int, k: int):
    pred = np.empty(len(df), dtype=object)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in skf.split(df["text"], df["route"]):
        fold = df.iloc[tr]
        fold = fold[fold["source"].isin(sources)]
        model, _ = build(candidate, seed)
        model.fit(fold["text"], fold["route"])
        pred[te] = model.predict(original_text(df).iloc[te])  # score on the original
    return pred


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-base-drop", type=float, default=0.01)
    ap.add_argument("--candidates", nargs="*")
    args = ap.parse_args(argv)
    ensure_dirs()
    params = load_params()
    seed = params["seed"]
    set_seed(seed)

    df = pd.concat(
        [pd.read_csv(PROCESSED / "train.csv"), pd.read_csv(PROCESSED / "val.csv")],
        ignore_index=True,
    )
    present = sorted(set(df["source"]) & set(OPTIONAL))
    missing = sorted(set(OPTIONAL) - set(present))
    if missing:
        print(f"note: {missing} not in the data (switched off in params.yaml?)")
    base = set(df["source"]) - set(OPTIONAL)
    labels = sorted(df["route"].unique())
    is_base = df["source"].isin(base).to_numpy()
    candidates = args.candidates or params["train"]["candidates"]

    variants = [
        tuple(c) for r in range(len(present) + 1) for c in itertools.combinations(present, r)
    ]
    tracking.set_experiment(params["mlflow"]["experiment"])
    rows = []
    for variant in variants:
        name = "base" + "".join(f"+{s}" for s in variant)
        for cand in candidates:
            pred = oof_predictions(df, base | set(variant), cand, seed, args.folds)
            y = df["route"].to_numpy()
            m = {
                "oof_macro_f1_all": _macro(y, pred, labels),
                "oof_macro_f1_base": _macro(y[is_base], pred[is_base], labels),
            }
            for s in present:
                mask = (df["source"] == s).to_numpy()
                # average over the routes this source has (CLINC150 has no llm rows)
                m[f"oof_macro_f1_{s}"] = _macro(y[mask], pred[mask], sorted(set(y[mask])))
            n_train = int(df["source"].isin(base | set(variant)).sum())
            with tracking.start_run(run_name=f"sources:{name}:{cand}"):
                tracking.log_params(
                    {
                        "stage": "source_selection",
                        "variant": name,
                        "candidate": cand,
                        "folds": args.folds,
                        "n_rows": n_train,
                        "seed": seed,
                    }
                )
                tracking.log_metrics(m)
            rows.append({"variant": name, "sources": list(variant), "candidate": cand, **m})
            print(
                f"{name:28s} {cand:18s} all={m['oof_macro_f1_all']:.4f} "
                f"base={m['oof_macro_f1_base']:.4f} "
                + " ".join(f"{s}={m[f'oof_macro_f1_{s}']:.4f}" for s in present)
            )

    table = pd.DataFrame(rows)
    mean = table.groupby("variant", sort=False)[
        [c for c in table.columns if c.startswith("oof_")]
    ].mean()
    base_f1 = mean.loc["base", "oof_macro_f1_base"]
    ok = mean[mean["oof_macro_f1_base"] >= base_f1 - args.max_base_drop]
    chosen = ok["oof_macro_f1_all"].idxmax()
    chosen_sources = table.loc[table["variant"] == chosen, "sources"].iloc[0]
    result = {
        "rule": f"max mean oof_macro_f1_all with oof_macro_f1_base >= base - {args.max_base_drop}",
        "chosen": chosen,
        "keep": chosen_sources,
        "drop": [s for s in present if s not in chosen_sources],
        "params_for_dropped": {s: OPTIONAL[s] for s in present if s not in chosen_sources},
        "mean_over_candidates": mean.round(4).to_dict(orient="index"),
        "runs": table.round(4).to_dict(orient="records"),
    }
    write_json(REPORTS / "source_selection.json", result)
    print(f"\nmean over candidates:\n{mean.round(4).to_string()}")
    print(f"\nchosen: {chosen} (drop: {result['drop'] or 'nothing'})")
    return result


if __name__ == "__main__":
    main()
