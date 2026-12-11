"""Evidently drift report: is live traffic still like the data the router was trained on?

Compares recent messages with the router's training reference on three columns:
  text_length      message length (live: length of the PII-masked text in audit_log)
  confidence       the router's top probability
  predicted_route  the route the router chose

It explains drift; it does not decide anything. Rejaa's ml/detect.py stays the retrain
decision. This report is the picture to look at when detect.py (or the Grafana router
panels) says something changed.

Reference: ml/reports/reference.csv if a training run has written one, else the snapshot
next to this file (copied from Rejaa's training run). Current traffic, one of:
  --database-url / DATABASE_URL   the gateway's audit_log (docs/contracts.md §7.1)
  --current FILE.csv              an export with confidence + route/predicted_route and
                                  text_length or message_text
  --demo normal|drifted           synthetic traffic made from the reference (laptop only)

  python drift_report.py --demo drifted
  python drift_report.py --current export.csv --since-days 7
  DATABASE_URL=postgresql://... python drift_report.py

Writes to --out (default $DRIFT_OUT, else ./reports):
  drift_status.json   always: when it ran and what happened (ok, no_data, error)
  drift_summary.json  per-column results and the numbers detect.py watches
  drift_report.html   Evidently's full report (open in a browser)
On the VM the scheduled job (deploy/scripts/drift.sh) writes them to the drift-reports
volume, and the Admin page's Drift tab reads them.

Exit codes: 0 report written, 3 no data to compare yet (not an error), 2 bad usage,
1 anything else.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAINING_REFERENCE = ROOT / "ml" / "reports" / "reference.csv"
SNAPSHOT_REFERENCE = HERE / "reference.csv"
OUT = Path(os.getenv("DRIFT_OUT", HERE / "reports"))

NUMERICAL = ["text_length", "confidence"]
CATEGORICAL = ["predicted_route"]
COLUMNS = NUMERICAL + CATEGORICAL
# Photos are routed by a hard rule, not by the text model, so they are not compared.
TEXT_ROUTES = ("slm", "rag", "llm", "handoff")
# Effective threshold = max(policy 0.70, model tau 0.76): docs/contracts.md §7.5.
DEFAULT_TAU = 0.76

# Same table and columns as ml/feedback_io.py's TRAFFIC_SQL, plus the masked text's length.
TRAFFIC_SQL = """
SELECT a.created_at, a.route AS predicted_route, a.confidence,
       LENGTH(a.message_text) AS text_length
FROM audit_log a
WHERE a.created_at > :since AND a.confidence IS NOT NULL
ORDER BY a.created_at DESC
LIMIT :limit
"""


# ------------------------------------------------------------------ loading
def reference_path(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit)
    return TRAINING_REFERENCE if TRAINING_REFERENCE.exists() else SNAPSHOT_REFERENCE


def load_reference(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    return prepare(df)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise an export or a query result to the three compared columns."""
    df = df.copy()
    if "predicted_route" not in df.columns and "route" in df.columns:
        df["predicted_route"] = df["route"]
    if "text_length" not in df.columns and "message_text" in df.columns:
        df["text_length"] = df["message_text"].fillna("").str.len()
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"current traffic lacks columns {sorted(missing)}")
    df = df[df["predicted_route"].isin(TEXT_ROUTES) & df["confidence"].notna()]
    out = df[COLUMNS].copy()
    out["text_length"] = out["text_length"].astype(int)
    out["confidence"] = out["confidence"].astype(float)
    out["predicted_route"] = out["predicted_route"].astype(str)
    return out.reset_index(drop=True)


def from_csv(path: str, since_days: int | None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if since_days and "created_at" in df.columns:
        since = datetime.now(UTC) - timedelta(days=since_days)
        df = df[pd.to_datetime(df["created_at"], utc=True) > since]
    return prepare(df)


def from_database(url: str, since_days: int, limit: int) -> pd.DataFrame:
    from sqlalchemy import create_engine, text

    if url.startswith("postgresql://"):  # psycopg 3, as in ml/feedback_io.py
        url = "postgresql+psycopg://" + url[len("postgresql://") :]
    since = datetime.now(UTC) - timedelta(days=since_days)
    with create_engine(url).connect() as conn:
        df = pd.read_sql(text(TRAFFIC_SQL), conn, params={"since": since, "limit": limit})
    return prepare(df)


def demo_traffic(reference: pd.DataFrame, kind: str, n: int = 400, seed: int = 7) -> pd.DataFrame:
    """Synthetic 'current' traffic built from the reference. Laptop demos only.

    normal:  a resample of the reference, so nothing should drift.
    drifted: longer messages, a less sure router, and more cloud/handoff traffic, like a
             new kind of customer question the router was not trained on.
    """
    rng = np.random.default_rng(seed)
    if kind == "normal":
        return reference.sample(n, replace=True, random_state=seed).reset_index(drop=True)
    if kind != "drifted":
        raise ValueError("demo must be 'normal' or 'drifted'")
    weights = reference["predicted_route"].map({"llm": 3.0, "handoff": 3.0}).fillna(1.0)
    cur = reference.sample(n, replace=True, weights=weights, random_state=seed)
    cur = cur.reset_index(drop=True)
    cur["text_length"] = (cur["text_length"] * rng.uniform(1.3, 2.2, n)).round().astype(int)
    cur["confidence"] = (cur["confidence"] * rng.uniform(0.6, 0.95, n)).clip(0.2, 1).round(4)
    return cur


# ------------------------------------------------------------------ comparing
def stats(df: pd.DataFrame, tau: float) -> dict:
    """The numbers detect.py also watches, plus the route mix."""
    shares = df["predicted_route"].value_counts(normalize=True)
    return {
        "rows": len(df),
        "mean_confidence": round(float(df["confidence"].mean()), 4),
        "below_tau_rate": round(float((df["confidence"] < tau).mean()), 4),
        "median_text_length": float(df["text_length"].median()),
        "route_share": {r: round(float(shares.get(r, 0.0)), 4) for r in TEXT_ROUTES},
    }


def run_report(reference: pd.DataFrame, current: pd.DataFrame, title: str):
    """Evidently's data drift preset over the three columns. Returns the snapshot."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL)
    report = Report([DataDriftPreset()])
    return report.run(
        current_data=Dataset.from_pandas(current, data_definition=definition),
        reference_data=Dataset.from_pandas(reference, data_definition=definition),
        name=title,
    )


def drift_by_column(snapshot, threshold: float = 0.05) -> dict:
    """{column: {"p_value", "method", "drifted"}} from the snapshot's ValueDrift metrics."""
    out = {}
    for m in snapshot.dict()["metrics"]:
        cfg = m["config"]
        if cfg.get("type", "").endswith("ValueDrift"):
            p = float(m["value"])
            limit = cfg.get("threshold", threshold)
            out[cfg["column"]] = {
                "p_value": p,
                "method": cfg.get("method", ""),
                "drifted": p < limit,
            }
    return out


def summarise(reference, current, snapshot, tau: float, source: str, ref_path: Path) -> dict:
    columns = drift_by_column(snapshot)
    drifted = sorted(c for c, v in columns.items() if v["drifted"])
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": source,
        "reference": str(ref_path.relative_to(ROOT) if ref_path.is_relative_to(ROOT) else ref_path),
        "tau": tau,
        "drift_detected": bool(drifted),
        "drifted_columns": drifted,
        "columns": columns,
        "reference_stats": stats(reference, tau),
        "current_stats": stats(current, tau),
    }


# ------------------------------------------------------------------ CLI
def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group()
    src.add_argument("--current", help="CSV export of recent traffic")
    src.add_argument("--database-url", help="Postgres URL (default: $DATABASE_URL)")
    src.add_argument("--demo", choices=["normal", "drifted"], help="synthetic traffic")
    p.add_argument("--reference", help="reference CSV (default: training run, else snapshot)")
    p.add_argument("--since-days", type=int, default=7, help="how far back to look (default 7)")
    p.add_argument("--limit", type=int, default=5000, help="most recent messages to use")
    p.add_argument("--tau", type=float, default=DEFAULT_TAU, help="effective threshold")
    p.add_argument("--min-rows", type=int, default=50, help="refuse to compare fewer rows")
    p.add_argument("--out", default=str(OUT), help="output folder")
    return p.parse_args(argv)


EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_NO_DATA = 0, 1, 2, 3


def write_status(out: Path, status: str, message: str, source: str = "") -> None:
    """drift_status.json: what the last run did, so the Admin tab can say why it's empty."""
    out.mkdir(parents=True, exist_ok=True)
    body = {
        "ran_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "status": status,
        "message": message,
        "source": source,
    }
    (out / "drift_status.json").write_text(json.dumps(body, indent=2) + "\n")


def missing_table(exc: Exception) -> bool:
    """True when audit_log doesn't exist yet (the gateway hasn't created it)."""
    return "audit_log" in str(exc) and any(
        w in str(exc).lower() for w in ("does not exist", "no such table", "undefinedtable")
    )


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    out = Path(args.out)
    try:
        return run(args, out)
    except Exception as exc:  # noqa: BLE001  record any failure for the Admin tab
        if missing_table(exc):
            msg = "The gateway has not created the audit_log table yet."
            write_status(out, "no_data", msg, "audit_log")
            print(msg, file=sys.stderr)
            return EXIT_NO_DATA
        write_status(out, "error", f"{type(exc).__name__}: {exc}"[:500])
        raise


def run(args: argparse.Namespace, out: Path) -> int:
    ref_path = reference_path(args.reference)
    reference = load_reference(ref_path)

    if args.demo:
        current, source = demo_traffic(reference, args.demo), f"synthetic ({args.demo})"
    elif args.current:
        current, source = from_csv(args.current, args.since_days), f"CSV {args.current}"
    else:
        url = args.database_url or os.getenv("DATABASE_URL")
        if not url:
            print("No traffic: pass --current, --demo, or set DATABASE_URL.", file=sys.stderr)
            return EXIT_USAGE
        current = from_database(url, args.since_days, args.limit)
        source = f"audit_log, last {args.since_days} days"

    if len(current) < args.min_rows:
        msg = (
            f"Only {len(current)} text messages in {source}; need {args.min_rows} for a "
            "meaningful comparison."
        )
        write_status(out, "no_data", msg, source)
        print(msg, file=sys.stderr)
        return EXIT_NO_DATA

    title = f"ModelRoute router drift: {source}"
    snapshot = run_report(reference, current, title)
    summary = summarise(reference, current, snapshot, args.tau, source, ref_path)

    out.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out / "drift_report.html"))
    (out / "drift_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    verdict = (
        "DRIFT in " + ", ".join(summary["drifted_columns"])
        if summary["drift_detected"]
        else "no drift"
    )
    print(f"{verdict} ({len(current)} messages vs {len(reference)} reference rows, {source})")
    write_status(out, "ok", verdict, source)
    print(f"report: {out / 'drift_report.html'}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
