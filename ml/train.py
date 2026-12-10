"""Stage: train and compare router candidates, choose tau, save the best.

Candidates (params.yaml):
  tfidf_char_lr      char n-gram TF-IDF + logistic regression (fast, robust to typos)
  tfidf_wordchar_lr  word + char TF-IDF + logistic regression
  embed_lr           sentence embeddings + LR     (experimental; needs sentence-transformers)
  tfidf_lgbm         word + char TF-IDF + LightGBM (experimental; needs lightgbm)

Every candidate is trained twice, plain and calibrated (CalibratedClassifierCV, sigmoid,
cv=train.cv_folds, ensemble=False so the shipped model is one pipeline), and each variant
is one MLflow run. train.calibrate says which variant is deployed.

Model choice and tau use cross-validation on train + val, never the test or team set:
  - 5-fold out-of-fold (OOF) probabilities for each variant;
  - best = highest OOF macro-F1 among the variants of the deployed kind;
  - tau = lowest threshold >= train.min_tau where OOF auto-routed precision
          >= train.target_precision + train.tau_margin (the margin is headroom so tau
          still meets the gate on unseen data).
The chosen variant is then refit on all of train + val and measured on the test split.

Outputs: models/router/{model.joblib,meta.json}, reports/train_metrics.json, confusion PNGs,
reports/reference.csv (test split: text length, true/predicted route, confidence) for
Evidently, and the drift reference (ref_mean_confidence, ref_below_tau_rate) in meta.json.
MLflow logs model size (MB) and one-message latency; every run is tagged with the git
commit and the dvc.lock data hash (tracking.run_tags).
Registering in the MLflow registry is retrain.py's job (after the quality gate);
`--register challenger` does it by hand.

  python train.py                         # deployable candidates
  python train.py --only embed_lr --out /tmp/embed   # one experiment per run (README)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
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
    original_text,
    set_seed,
    write_json,
)
from joblib import Parallel, delayed
from metrics import choose_tau, confusion_png, evaluate
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline


def _char():
    return TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, lowercase=True
    )


def _wordchar():
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    return FeatureUnion([("word", word), ("char", _char())])


def lr_settings() -> dict:
    """LR C and class_weight from params.yaml train.lr (chosen by tune_lr.py, 5-fold CV)."""
    cfg = load_params()["train"].get("lr", {})
    cw = cfg.get("class_weight", "balanced")
    return {"C": float(cfg.get("C", 5.0)), "class_weight": None if cw in (None, "none") else cw}


def _lr(seed, C=None, class_weight="params"):  # noqa: N803 - sklearn's name
    s = lr_settings()
    if C is not None:
        s["C"] = C
    if class_weight != "params":
        s["class_weight"] = class_weight
    return LogisticRegression(max_iter=3000, random_state=seed, **s)


def build(name: str, seed: int):
    """Return (pipeline, params), or None if the candidate's library is missing."""
    if name == "tfidf_char_lr":
        pipe = Pipeline([("tfidf", _char()), ("clf", _lr(seed))])
        return pipe, {"features": "char_wb 2-5", "clf": "lr", **lr_settings()}
    if name == "tfidf_wordchar_lr":
        pipe = Pipeline([("tfidf", _wordchar()), ("clf", _lr(seed))])
        return pipe, {"features": "word 1-2 + char_wb 2-5", "clf": "lr", **lr_settings()}
    if name == "embed_lr":
        if importlib.util.find_spec("sentence_transformers") is None:
            return None
        sys.path.insert(0, str(REPO_ROOT))  # the transformer lives in router/ for the gateway
        from router.features import SentenceEmbedder

        cfg = load_params()["train"].get("embed", {})
        emb = SentenceEmbedder(**cfg) if cfg else SentenceEmbedder()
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


def build_variant(name: str, calibrated: bool, seed: int, folds: int):
    """(model, params) for a candidate, optionally wrapped in sigmoid calibration."""
    built = build(name, seed)
    if built is None:
        return None
    model, p = built
    if calibrated:
        model = CalibratedClassifierCV(model, method="sigmoid", cv=folds, ensemble=False)
    return model, {**p, "calibration": "sigmoid" if calibrated else "none"}


def variant_name(name: str, calibrated: bool) -> str:
    return f"{name}+cal" if calibrated else name


def data_hash() -> str:
    h = hashlib.sha256()
    for f in ("train", "val", "test"):
        h.update((PROCESSED / f"{f}.csv").read_bytes())
    return h.hexdigest()[:12]


def _fit_fold(model, x_train, y_train, x_score):
    m = clone(model).fit(x_train, y_train)
    return m.predict_proba(x_score), [str(c) for c in m.classes_]


def oof_scores(model, df, folds, seed, target, min_tau, n_jobs):
    """Out-of-fold probabilities on df -> (classes, metrics incl. tau).

    Each fold trains on the (augmented) "text" and scores its held-out rows on their
    ORIGINAL text (common.original_text): augmentation is training-only."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    t0 = time.time()
    x_fit, x_score, y = df["text"], original_text(df), df["route"]
    classes = sorted(y.unique())
    splits = list(skf.split(x_fit, y))
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_fold)(model, x_fit.iloc[tr], y.iloc[tr], x_score.iloc[te]) for tr, te in splits
    )
    proba = np.zeros((len(df), len(classes)))
    for (_, te), (p, fold_classes) in zip(splits, results, strict=True):
        assert fold_classes == classes, (fold_classes, classes)
        proba[te] = p
    tau_info = choose_tau(df["route"], proba, classes, target, min_tau)
    m = evaluate(df["route"], proba, classes, tau_info["tau"])
    m.update(
        cv_seconds=time.time() - t0,
        tau=tau_info["tau"],
        tau_met_target=float(tau_info["met_target"]),
    )
    return classes, m


def latency_ms(model, texts: list[str], n: int = 200) -> float:
    """Mean time for one message at a time, as the gateway calls it (embedding cache off,
    as in the gateway: the test texts were already encoded)."""
    sample = texts[:n]
    cache = os.environ.pop("ROUTER_EMBED_CACHE", None)
    try:
        model.predict_proba(sample[:1])  # warm-up
        t0 = time.perf_counter()
        for t in sample:
            model.predict_proba([t])
        return (time.perf_counter() - t0) * 1000 / len(sample)
    finally:
        if cache is not None:
            os.environ["ROUTER_EMBED_CACHE"] = cache


# meta.json keys copied onto the registered model version (retrain.py uses them too);
# detect.py reads tau and the ref_* drift reference back from @production.
REGISTER_TAGS = (
    "version",
    "tau",
    "candidate",
    "data_hash",
    "ref_mean_confidence",
    "ref_below_tau_rate",
    "ref_accuracy",
)


def write_reference(model, classes: list[str], test: pd.DataFrame, tau: float) -> dict:
    """reports/reference.csv for Evidently (test split, no message text) + drift stats."""
    texts = original_text(test)
    proba = model.predict_proba(texts)
    conf = proba.max(axis=1)
    ref = pd.DataFrame(
        {
            "text_length": texts.str.len(),
            "route": test["route"],
            "predicted_route": [classes[i] for i in proba.argmax(axis=1)],
            "confidence": conf.round(4),
        }
    )
    ref.to_csv(REPORTS / "reference.csv", index=False)
    return {
        "ref_mean_confidence": round(float(conf.mean()), 4),
        "ref_below_tau_rate": round(float((conf < tau).mean()), 4),
        # online-accuracy baseline for detect.py (top-route accuracy on the test split)
        "ref_accuracy": round(float((ref["predicted_route"] == ref["route"]).mean()), 4),
    }


def _no_cm(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "confusion"}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="train only these candidates")
    ap.add_argument("--register", nargs="*", metavar="ALIAS", help="register with these aliases")
    ap.add_argument("--out", default=str(MODELS / "router"))
    args = ap.parse_args(argv)
    os.environ.setdefault("ROUTER_EMBED_CACHE", "1")  # embed_lr: encode each text once

    ensure_dirs()
    params = load_params()
    tp_cfg = params["train"]
    seed = params["seed"]
    folds = int(tp_cfg.get("cv_folds", 5))
    margin = float(tp_cfg.get("tau_margin", 0.01))
    target = float(tp_cfg["target_precision"]) + margin
    min_tau = float(tp_cfg["min_tau"])
    deploy_calibrated = bool(tp_cfg.get("calibrate", False))
    n_jobs = tp_cfg.get("n_jobs", 1)
    no_cal = set(tp_cfg.get("uncalibrated_only", []))
    set_seed(seed)

    trainval = pd.concat(
        [pd.read_csv(PROCESSED / "train.csv"), pd.read_csv(PROCESSED / "val.csv")],
        ignore_index=True,
    )
    test = pd.read_csv(PROCESSED / "test.csv")
    team = pd.read_csv(PROCESSED / "team_test.csv")
    dh = data_hash()

    tracking.set_experiment(params["mlflow"]["experiment"])
    results = {}
    for name in args.only or tp_cfg["candidates"]:
        for calibrated in (False, True):
            if calibrated and name in no_cal:
                print(f"skip {name}+cal: train.uncalibrated_only")
                continue
            built = build_variant(name, calibrated, seed, folds)
            if built is None:
                print(f"skip {name}: library not installed")
                break
            model, p = built
            vname = variant_name(name, calibrated)
            jobs = 1 if name == "embed_lr" else n_jobs  # one transformer in memory at a time
            with tracking.start_run(run_name=vname):
                tracking.log_params(
                    {
                        "candidate": name,
                        "variant": vname,
                        "seed": seed,
                        "n_trainval": len(trainval),
                        "data_hash": dh,
                        "cv_folds": folds,
                        "tau_target_precision": target,
                        **p,
                    }
                )
                classes, m = oof_scores(model, trainval, folds, seed, target, min_tau, jobs)
                tracking.log_metrics(m, prefix="cv_")
                png = REPORTS / f"confusion_cv_{vname}.png"
                confusion_png(m["confusion"], classes, png, f"{vname} (5-fold OOF)")
                tracking.log_artifact(png)
            results[vname] = {"name": name, "calibrated": calibrated, "classes": classes, "m": m}
            print(
                f"{vname:24s} cv macro-F1={m['macro_f1']:.4f} tau={m['tau']:.2f} "
                f"coverage={m['coverage']:.2%} auto-precision={m['auto_precision']:.3f}"
            )

    if not results:
        sys.exit("no candidate could be trained")
    eligible = {k: r for k, r in results.items() if r["calibrated"] == deploy_calibrated}
    best = max(eligible or results, key=lambda k: results[k]["m"]["macro_f1"])
    chosen = results[best]
    cvm, tau = chosen["m"], chosen["m"]["tau"]

    model, p = build_variant(chosen["name"], chosen["calibrated"], seed, folds)
    t0 = time.time()
    model.fit(trainval["text"], trainval["route"])
    fit_s = time.time() - t0
    classes = [str(c) for c in model.classes_]

    report = {
        "best": best,
        "tau": tau,
        "tau_target_precision": target,
        "data_hash": dh,
        "cv": _no_cm(cvm),
        "candidates": {
            k: {
                "cv_macro_f1": r["m"]["macro_f1"],
                "tau": r["m"]["tau"],
                "coverage": r["m"]["coverage"],
                "auto_precision": r["m"]["auto_precision"],
            }
            for k, r in results.items()
        },
    }
    for split_name, df in [("test", test), ("team_test", team)]:
        if len(df):
            m = evaluate(df["route"], model.predict_proba(original_text(df)), classes, tau)
            report[split_name] = m
            png = REPORTS / f"confusion_{split_name}.png"
            confusion_png(m["confusion"], classes, png, f"{best} ({split_name})")
    ref = write_reference(model, classes, test, tau)

    version = f"{best.replace('+', '-')}-{dh}-{time.strftime('%Y%m%d%H%M')}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    size_mb = (out / "model.joblib").stat().st_size / 1e6
    ms = latency_ms(model, list(original_text(test)))
    meta = {
        "version": version,
        "candidate": best,
        "calibrated": chosen["calibrated"],
        "tau": tau,
        "tau_target_precision": target,
        "classes": classes,
        "routes": ROUTES,
        "data_hash": dh,
        "cv_macro_f1": cvm["macro_f1"],
        "test_macro_f1": report.get("test", {}).get("macro_f1"),
        "model_size_mb": round(size_mb, 3),
        "ms_per_msg": round(ms, 3),
        **ref,
    }
    write_json(out / "meta.json", meta)
    report.update(model_size_mb=size_mb, ms_per_msg=ms, fit_seconds=fit_s)

    with tracking.start_run(run_name=f"best:{best}"):
        tracking.log_params({"candidate": best, "data_hash": dh, "tau": tau, **p})
        tracking.log_metrics(_no_cm(cvm), prefix="cv_")
        tracking.log_metrics({"model_size_mb": size_mb, "ms_per_msg": ms, "fit_seconds": fit_s})
        tracking.log_metrics(ref)
        tracking.log_artifact(REPORTS / "reference.csv")
        for s in ("test", "team_test"):
            if s in report:
                tracking.log_metrics(_no_cm(report[s]), prefix=f"{s}_")
                tracking.log_artifact(REPORTS / f"confusion_{s}.png")

    if args.register:
        tags = {k: meta[k] for k in REGISTER_TAGS + ("test_macro_f1",)}
        params_mlflow = params["mlflow"]
        tracking.register(
            model, params_mlflow["model_name"], list(trainval["text"][:3]), tags, args.register
        )

    write_json(
        REPORTS / "train_metrics.json",
        {k: (_no_cm(v) if isinstance(v, dict) else v) for k, v in report.items()},
    )
    print(
        f"\nbest: {best}  tau={tau:.2f}  test macro-F1={meta['test_macro_f1']}  "
        f"{size_mb:.2f} MB  {ms:.2f} ms/msg  saved -> {out}"
    )
    return report


if __name__ == "__main__":
    main()
