"""Stage: train and compare router candidates, choose tau, save the best.

Candidates (params.yaml):
  tfidf_char_lr      char n-gram TF-IDF + logistic regression (fast, robust to typos)
  tfidf_wordchar_lr  word + char TF-IDF + logistic regression
  embed_lr           sentence embeddings + LR     (experimental; needs sentence-transformers)
  tfidf_lgbm         word + char TF-IDF + LightGBM (experimental; needs lightgbm)

Each candidate is one MLflow run. Best = highest val macro-F1; tau is chosen on val.
Outputs: models/router/{model.joblib,meta.json}, reports/train_metrics.json, confusion PNGs.
Registering in the MLflow registry is retrain.py's job (after the quality gate);
`--register challenger` does it by hand.

  python train.py                         # deployable candidates
  python train.py --only embed_lr tfidf_lgbm   # experiments, for the MLflow comparison
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import tracking
from common import (
    MODELS,
    PROCESSED,
    REPO_ROOT,
    REPORTS,
    ROUTES,
    ensure_dirs,
    load_params,
    set_seed,
    write_json,
)
from metrics import choose_tau, confusion_png, evaluate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def _char():
    return TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, lowercase=True
    )


def _wordchar():
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    return FeatureUnion([("word", word), ("char", _char())])


def _lr(seed):
    return LogisticRegression(max_iter=3000, C=5.0, class_weight="balanced", random_state=seed)


def build(name: str, seed: int):
    """Return (pipeline, params), or None if the candidate's library is missing."""
    if name == "tfidf_char_lr":
        pipe = Pipeline([("tfidf", _char()), ("clf", _lr(seed))])
        return pipe, {"features": "char_wb 2-5", "clf": "lr", "C": 5.0}
    if name == "tfidf_wordchar_lr":
        pipe = Pipeline([("tfidf", _wordchar()), ("clf", _lr(seed))])
        return pipe, {"features": "word 1-2 + char_wb 2-5", "clf": "lr", "C": 5.0}
    if name == "embed_lr":
        if importlib.util.find_spec("sentence_transformers") is None:
            return None
        sys.path.insert(0, str(REPO_ROOT))  # the transformer lives in router/ for the gateway
        from router.features import SentenceEmbedder

        emb = SentenceEmbedder()
        return Pipeline([("embed", emb), ("clf", _lr(seed))]), {"features": emb.model_name}
    if name == "tfidf_lgbm":
        if importlib.util.find_spec("lightgbm") is None:
            return None
        from lightgbm import LGBMClassifier

        clf = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.08,
            num_leaves=31,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
        )
        return Pipeline([("tfidf", _wordchar()), ("clf", clf)]), {"clf": "lightgbm"}
    raise ValueError(f"unknown candidate {name}")


def data_hash() -> str:
    h = hashlib.sha256()
    for f in ("train", "val", "test"):
        h.update((PROCESSED / f"{f}.csv").read_bytes())
    return h.hexdigest()[:12]


def fit_and_score(model, train, val, target_precision, min_tau):
    t0 = time.time()
    model.fit(train["text"], train["route"])
    fit_s = time.time() - t0
    classes = [str(c) for c in model.classes_]
    t0 = time.time()
    proba = model.predict_proba(val["text"])
    ms_per_msg = (time.time() - t0) * 1000 / len(val)
    tau_info = choose_tau(val["route"], proba, classes, target_precision, min_tau)
    m = evaluate(val["route"], proba, classes, tau_info["tau"])
    m.update(
        fit_seconds=fit_s,
        ms_per_msg=ms_per_msg,
        tau=tau_info["tau"],
        tau_met_target=float(tau_info["met_target"]),
    )
    return model, classes, m


def _no_cm(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "confusion"}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="train only these candidates")
    ap.add_argument("--register", nargs="*", metavar="ALIAS", help="register with these aliases")
    ap.add_argument("--out", default=str(MODELS / "router"))
    args = ap.parse_args(argv)

    ensure_dirs()
    params = load_params()
    seed, tp, min_tau = (
        params["seed"],
        params["train"]["target_precision"],
        params["train"]["min_tau"],
    )
    set_seed(seed)
    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    team = pd.read_csv(PROCESSED / "team_test.csv")
    dh = data_hash()

    tracking.set_experiment(params["mlflow"]["experiment"])
    results = {}
    for name in args.only or params["train"]["candidates"]:
        built = build(name, seed)
        if built is None:
            print(f"skip {name}: library not installed")
            continue
        model, p = built
        with tracking.start_run(run_name=name):
            tracking.log_params(
                {"candidate": name, "seed": seed, "n_train": len(train), "data_hash": dh, **p}
            )
            model, classes, m = fit_and_score(model, train, val, tp, min_tau)
            tracking.log_metrics(m, prefix="val_")
            png = REPORTS / f"confusion_val_{name}.png"
            confusion_png(m["confusion"], classes, png, f"{name} (val)")
            tracking.log_artifact(png)
        results[name] = (model, classes, m)
        print(
            f"{name:20s} val macro-F1={m['macro_f1']:.4f} tau={m['tau']:.2f} "
            f"coverage={m['coverage']:.2%} auto-precision={m['auto_precision']:.3f} "
            f"{m['ms_per_msg']:.2f}ms/msg"
        )

    if not results:
        sys.exit("no candidate could be trained")
    best = max(results, key=lambda k: results[k][2]["macro_f1"])
    model, classes, vm = results[best]
    tau = vm["tau"]

    report = {
        "best": best,
        "tau": tau,
        "data_hash": dh,
        "val": _no_cm(vm),
        "candidates": {
            k: {"val_macro_f1": r[2]["macro_f1"], "tau": r[2]["tau"]} for k, r in results.items()
        },
    }
    for split_name, df in [("test", test), ("team_test", team)]:
        if len(df):
            m = evaluate(df["route"], model.predict_proba(df["text"]), classes, tau)
            report[split_name] = m
            png = REPORTS / f"confusion_{split_name}.png"
            confusion_png(m["confusion"], classes, png, f"{best} ({split_name})")

    version = f"{best}-{dh}-{time.strftime('%Y%m%d%H%M')}"
    meta = {
        "version": version,
        "candidate": best,
        "tau": tau,
        "classes": classes,
        "routes": ROUTES,
        "data_hash": dh,
        "val_macro_f1": vm["macro_f1"],
        "test_macro_f1": report.get("test", {}).get("macro_f1"),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    write_json(out / "meta.json", meta)

    with tracking.start_run(run_name=f"best:{best}"):
        tracking.log_params({"candidate": best, "data_hash": dh, "tau": tau})
        tracking.log_metrics(_no_cm(vm), prefix="val_")
        for s in ("test", "team_test"):
            if s in report:
                tracking.log_metrics(_no_cm(report[s]), prefix=f"{s}_")
                tracking.log_artifact(REPORTS / f"confusion_{s}.png")

    if args.register:
        tags = {k: meta[k] for k in ("version", "tau", "candidate", "data_hash", "test_macro_f1")}
        params_mlflow = params["mlflow"]
        tracking.register(
            model, params_mlflow["model_name"], list(val["text"][:3]), tags, args.register
        )

    write_json(
        REPORTS / "train_metrics.json",
        {k: (_no_cm(v) if isinstance(v, dict) else v) for k, v in report.items()},
    )
    print(f"\nbest: {best}  tau={tau:.2f}  test macro-F1={meta['test_macro_f1']}  saved -> {out}")
    return report


if __name__ == "__main__":
    main()
