"""One-off: final refit of the experimental tfidf_lgbm candidate, for the README comparison.

Why this script exists: on Windows, LightGBM 4.7.0 crashes in its final refit
(`OSError: exception: access violation reading 0x0000000000000000` in
LGBM_DatasetSetField) when pandas/numpy-based code has been imported BEFORE lightgbm.
Importing lightgbm first avoids it. train.py's cross-validation only worked because its
joblib workers happened to load lightgbm early. LightGBM is not deployed, so the
workaround lives here and not in the pipeline.

It does NOT redo the cross-validation: it refits the plain variant on train+val with the
tau from its 5-fold CV run (0.97, MLflow run "tfidf_lgbm"), then reports test and team
metrics, model size, ms/message and peak memory in a fresh process.

  cd ml
  python scripts/refit_lgbm.py --out /tmp/lgbm --tau 0.97
"""

# isort: off
import lightgbm  # noqa: F401  (must be the first import: see above)

# isort: on
import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML))

PROBE_TEXTS = ["what is the annual fee", "I was charged twice", "I want to speak to a human"] * 20


def probe(model_dir: str) -> None:
    """Fresh process: load the model, route messages one at a time, print peak memory."""
    import joblib
    import psutil

    proc = psutil.Process()
    t0 = time.perf_counter()
    model = joblib.load(Path(model_dir) / "model.joblib")
    model.predict_proba(["please block my debit card"])
    load_s = time.perf_counter() - t0
    for t in PROBE_TEXTS:
        model.predict_proba([t])
    info = proc.memory_info()
    peak = getattr(info, "peak_wset", info.rss)  # Windows has a true peak; else RSS
    print(json.dumps({"peak_memory_mb": round(peak / 1e6), "cold_load_s": round(load_s, 1)}))


def refit(out: Path, tau: float) -> dict:
    import joblib
    import pandas as pd
    import train
    from common import PROCESSED, load_params
    from metrics import evaluate

    seed = load_params()["seed"]
    tv = pd.concat(
        [pd.read_csv(PROCESSED / "train.csv"), pd.read_csv(PROCESSED / "val.csv")],
        ignore_index=True,
    )
    model, _ = train.build_variant("tfidf_lgbm", False, seed, 5)
    t0 = time.time()
    model.fit(tv["text"], tv["route"])
    res = {"candidate": "tfidf_lgbm", "tau": tau, "fit_s": round(time.time() - t0, 1)}
    classes = [str(c) for c in model.classes_]
    for name in ("test", "team_test"):
        df = pd.read_csv(PROCESSED / f"{name}.csv")
        m = evaluate(df["route"], model.predict_proba(df["text"]), classes, tau)
        res[name] = {k: v for k, v in m.items() if k != "confusion"}
    test_texts = list(pd.read_csv(PROCESSED / "test.csv")["text"])
    res["ms_per_msg"] = round(train.latency_ms(model, test_texts), 2)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    res["model_size_mb"] = round((out / "model.joblib").stat().st_size / 1e6, 2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="folder for model.joblib + refit.json")
    ap.add_argument("--tau", type=float, default=0.97, help="tau from the 5-fold CV run")
    ap.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.probe:
        probe(args.out)
        return 0
    out = Path(args.out)
    res = refit(out, args.tau)
    p = subprocess.run(  # noqa: S603 - this script itself, fixed arguments
        [sys.executable, __file__, "--probe", "--out", str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    res.update(json.loads(p.stdout.strip().splitlines()[-1]))
    (out / "refit.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    t, tm = res["test"], res["team_test"]
    print(
        f"tfidf_lgbm tau={res['tau']} test macro-F1={t['macro_f1']:.4f} "
        f"auto-precision={t['auto_precision']:.4f} coverage={t['coverage']:.4f} "
        f"team macro-F1={tm['macro_f1']:.4f} size={res['model_size_mb']} MB "
        f"{res['ms_per_msg']} ms/msg peak={res['peak_memory_mb']} MB "
        f"cold={res['cold_load_s']}s fit={res['fit_s']}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
