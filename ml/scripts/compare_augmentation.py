"""Compare training-data setups on the SAME original-text folds and test split.

Setups (all from the current data/interim/*.csv for Banking77, CLINC150, CFPB, Bitext):
  old      : the generators as they were before augment.py: handoff variants with
             greetings/"please"/"asap"/"!!", casing and punctuation noise on handoff rows
             only (orig = the seed), rag questions lower-cased without "?" on rag rows only
             (orig = the clean question), Bitext 40 per intent, no augment.py
  new_b40  : handoff seeds once + rag questions clean, augment.py noise on every route
             (params data.augment), Bitext 40 per intent
  new_b80  : same, Bitext 80 per intent

Fair scoring: noise is training-only. Every setup trains on its own (noisy) text and is
scored on ORIGINAL texts, and only on the originals all setups share, with one fold
assignment and one test split (hash of the original text, as split.py). Each setup's
extra rows still train when their original falls outside the scored fold.
Logged to MLflow (experiment "<experiment>-augmentation"); results in
reports/augmentation_comparison.json.

  cd ml && python scripts/compare_augmentation.py
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import augment  # noqa: E402
import gen_handoff  # noqa: E402
import gen_rag_questions  # noqa: E402
import split  # noqa: E402
import tracking  # noqa: E402
from common import (  # noqa: E402
    INTERIM,
    REPORTS,
    SEEDS,
    TEAM,
    ensure_dirs,
    load_params,
    normalize,
    write_json,
)
from metrics import choose_tau, evaluate  # noqa: E402
from train import build  # noqa: E402

FOLDS = 5


# ---- the generators as they were before augment.py (route-specific noise) ----
def old_handoff(seeds: dict, affixes: dict, n: int, rng: random.Random) -> list[tuple]:
    out, seen = [], set()
    pool = [(c, s) for c in seeds for s in seeds[c]]
    for c, s in pool:
        seen.add(normalize(s))
        out.append((s, s, c))
    attempts = 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        c, s = rng.choice(pool)
        t = rng.choice(affixes["prefixes"]) + s + rng.choice(affixes["suffixes"])
        t = t.lower() if rng.random() < 0.3 else t
        t = re.sub(r"[.,!?']", "", t) if rng.random() < 0.2 else t
        if normalize(t) not in seen:
            seen.add(normalize(t))
            out.append((t, s, c))
    return out[:n]


def old_rag(seeds: dict, n: int, rng: random.Random) -> list[tuple]:
    out, seen = [], set()
    attempts = 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        if rng.random() < 0.2:
            q = rng.choice(seeds["islamic_templates"]).format(
                topic=rng.choice(seeds["islamic_topics"]), prod=rng.choice(seeds["products"])
            )
        else:
            q = rng.choice(seeds["templates"]).format(
                attr=rng.choice(seeds["attributes"]), prod=rng.choice(seeds["products"])
            )
        orig = q
        if rng.random() < 0.25:
            q = q.lower().rstrip("?")
        if normalize(q) not in seen:
            seen.add(normalize(q))
            out.append((q, orig))
    return out


def base_rows(bitext_n: int) -> pd.DataFrame:
    frames = [pd.read_csv(INTERIM / f) for f in ("banking77.csv", "cfpb.csv", "clinc.csv")]
    bitext = pd.read_csv(INTERIM / "bitext.csv")  # written with the largest cap: head(n) nests
    frames.append(bitext.groupby("intent", sort=False).head(bitext_n))
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].astype(str).str.strip()
    return df[["text", "route", "source", "intent"]]


def build_setups(params: dict) -> dict[str, pd.DataFrame]:
    seed, data = params["seed"], params["data"]
    rag_seeds = yaml.safe_load((SEEDS / "rag_topics.yaml").read_text(encoding="utf-8"))
    ho_seeds = yaml.safe_load((SEEDS / "handoff_seeds.yaml").read_text(encoding="utf-8"))
    affixes = augment.load_affixes()
    setups = {}

    # old: route-specific noise baked into the generators, no augment.py
    b = base_rows(40).assign(text_orig=lambda d: d["text"])
    rag = old_rag(rag_seeds, data["rag_n"], random.Random(seed))
    ho = old_handoff(ho_seeds, affixes, 420, random.Random(seed))
    old = pd.concat(
        [
            b,
            pd.DataFrame(rag, columns=["text", "text_orig"]).assign(route="rag", source="rag_gen"),
            pd.DataFrame(ho, columns=["text", "text_orig", "intent"]).assign(
                route="handoff", source="handoff_gen"
            ),
        ],
        ignore_index=True,
    )
    setups["old"] = old[~old["text"].map(normalize).duplicated(keep="last")]

    # new: clean generators + route-neutral augment.py noise
    rag_new = gen_rag_questions.generate(rag_seeds, data["rag_n"], random.Random(seed))
    ho_new = gen_handoff.generate(ho_seeds)
    for name, bn in (("new_b40", 40), ("new_b80", 80)):
        df = pd.concat(
            [
                base_rows(bn),
                pd.DataFrame({"text": rag_new, "route": "rag", "source": "rag_gen"}),
                pd.DataFrame(ho_new, columns=["text", "intent"]).assign(
                    route="handoff", source="handoff_gen"
                ),
            ],
            ignore_index=True,
        )
        df["text_orig"] = df["text"]
        df = augment.augment(df, data["augment"], seed, affixes)
        setups[name] = df[~df["text_orig"].map(normalize).duplicated(keep="last")]
    return setups


def _fit_score(model_name, seed, x, y, x_score):
    m, _ = build(model_name, seed)
    m.fit(x, y)
    return m.predict_proba(x_score), [str(c) for c in m.classes_]


def main() -> dict:
    ensure_dirs()
    params = load_params()
    seed = params["seed"]
    tp = params["train"]
    target = float(tp["target_precision"]) + float(tp.get("tau_margin", 0.01))
    model_name = tp["candidates"][0]
    team = pd.read_csv(TEAM / "test_messages.csv")
    team_keys = set(team["text"].map(normalize))  # leakage removal only, as in split.py

    setups = build_setups(params)
    for name, df in setups.items():
        df["k"] = df["text_orig"].map(normalize)
        setups[name] = df[~df["k"].isin(team_keys) & ~df["text"].map(normalize).isin(team_keys)]

    # one split and fold assignment, from the original text (same hash as split.py)
    common_keys = set.intersection(*(set(df["k"]) for df in setups.values()))
    s = params["split"]
    origs = pd.concat([df[["k", "text_orig", "route"]] for df in setups.values()])
    origs = origs.drop_duplicates("k").set_index("k")
    part = split.assign(origs["text_orig"], s["val_size"], s["test_size"], seed)
    part.index = origs.index
    fold = origs["text_orig"].map(lambda t: int(split.bucket(t, seed + 1) * FOLDS))
    scored = origs.loc[sorted(common_keys)]
    cv_keys = scored.index[part.loc[scored.index] != "test"]
    test_keys = scored.index[part.loc[scored.index] == "test"]
    print(
        f"scored originals: {len(cv_keys)} CV + {len(test_keys)} test "
        f"(shared by all {len(setups)} setups)"
    )

    tracking.set_experiment(params["mlflow"]["experiment"] + "-augmentation")
    results = {}
    for name, df in setups.items():
        trainval = df[part.loc[df["k"]].to_numpy() != "test"]
        jobs = []
        for k in range(FOLDS):
            tr = trainval[fold.loc[trainval["k"]].to_numpy() != k]
            keys = [c for c in cv_keys if fold.loc[c] == k]
            jobs.append((tr, keys))
        out = Parallel(n_jobs=tp.get("n_jobs", 4))(
            delayed(_fit_score)(
                model_name,
                seed,
                tr["text"],
                tr["route"],
                scored.loc[keys, "text_orig"],
            )
            for tr, keys in jobs
        )
        classes = out[0][1]
        proba = pd.DataFrame(
            np.vstack([p for p, _ in out]),
            index=[c for _, keys in jobs for c in keys],
            columns=classes,
        ).loc[cv_keys]
        y = scored.loc[cv_keys, "route"]
        tau = choose_tau(y, proba.to_numpy(), classes, target, tp["min_tau"])["tau"]
        cv = evaluate(y, proba.to_numpy(), classes, tau)
        p_test, cls = _fit_score(
            model_name,
            seed,
            trainval["text"],
            trainval["route"],
            scored.loc[test_keys, "text_orig"],
        )
        te = evaluate(scored.loc[test_keys, "route"], p_test, cls, tau)
        r = {
            "train_rows": len(trainval),
            "cv_macro_f1": round(cv["macro_f1"], 4),
            "tau": tau,
            "cv_coverage": round(cv["coverage"], 4),
            "test_macro_f1": round(te["macro_f1"], 4),
            "test_auto_precision": round(te["auto_precision"], 4),
            "test_coverage": round(te["coverage"], 4),
        }
        results[name] = r
        with tracking.start_run(run_name=f"augmentation-{name}"):
            tracking.log_params({"setup": name, "model": model_name, "scored": "original text"})
            tracking.log_metrics({k: v for k, v in r.items() if k != "train_rows"})
        print(name, r)
    write_json(REPORTS / "augmentation_comparison.json", results)
    return results


if __name__ == "__main__":
    main()
