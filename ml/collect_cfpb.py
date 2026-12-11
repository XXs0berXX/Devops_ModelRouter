"""Stage: complaint narratives from the CFPB complaint database -> route "llm".

Source: ml/data/raw/cfpb_complaints.csv, committed with the repo, built by
scripts/extract_cfpb.py from the CFPB narratives archive (the search API and the live bulk
file no longer publish narratives). Its "text" column is already shortened by shorten()
below; a raw export with a narrative column is shortened here instead.

DISABLED by default (data.cfpb_n: 0): adding 500 CFPB rows made the router send long or
formal messages to llm and lowered the team test macro-F1 from 0.720 to 0.614 (see the
README and reports/metrics_cfpb.json). Set cfpb_n > 0 to try again.

Narratives are long and US-specific, while live chat messages are short. To stop the
router from learning "long text = complaint", we keep only the first 1-3 sentences
and cap the length. CFPB already redacts PII as XXXX; we strip that.
Output: data/interim/cfpb.csv
"""

from __future__ import annotations

import argparse
import random
import re

import pandas as pd
from common import INTERIM, RAW, ensure_dirs, load_params, set_seed

PRODUCTS = [
    "Checking or savings account",
    "Credit card",
    "Prepaid card",
    "Credit card or prepaid card",  # name used before the CFPB split it in two
    "Money transfer, virtual currency, or money service",
]
NARRATIVE_COLS = ["text", "Consumer complaint narrative", "complaint_what_happened"]


def _from_csv() -> tuple[pd.Series, bool] | None:
    """(texts, already_short) from raw/cfpb_complaints.csv, or None if it is missing."""
    path = RAW / "cfpb_complaints.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, low_memory=False)
    col = next(c for c in NARRATIVE_COLS if c in df.columns)
    if "Product" in df.columns:
        df = df[df["Product"].isin(PRODUCTS)]
    if "Sub-product" in df.columns:
        df = df[df["Sub-product"] != "Virtual currency"]
    return df[col].dropna(), col == "text"


def shorten(text: str, rng: random.Random, max_chars: int) -> str:
    text = re.sub(r"X{2,}[/X\d]*", "", text)  # CFPB redaction marks
    text = re.sub(r"\{\$[\d.,]+\}", "some money", text)  # {$500.00}
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    short = " ".join(sentences[: rng.randint(1, 3)])
    return short[:max_chars].rsplit(" ", 1)[0] if len(short) > max_chars else short


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--allow-fail",
        action="store_true",
        help="write an empty file instead of failing when raw/cfpb_complaints.csv is missing",
    )
    args = ap.parse_args(argv)
    ensure_dirs()
    params = load_params()
    p = params["data"]
    set_seed(params["seed"])
    rng = random.Random(params["seed"])

    n = int(p.get("cfpb_n") or 0)
    found = _from_csv() if n > 0 else None
    if n <= 0:
        print("CFPB disabled (data.cfpb_n is 0)")
        texts, already_short = pd.Series([], dtype=str), True
    elif found is None:
        msg = f"no {RAW / 'cfpb_complaints.csv'} (build it with scripts/extract_cfpb.py)"
        if not args.allow_fail:
            raise SystemExit(msg)
        print(f"WARNING: {msg}; continuing without CFPB complaints")
        texts, already_short = pd.Series([], dtype=str), True
    else:
        texts, already_short = found

    texts = texts.drop_duplicates().sample(frac=1, random_state=params["seed"])
    if not already_short:
        texts = [shorten(t, rng, p["max_chars"]) for t in texts]
    short = [t for t in texts if len(t) >= 20][:n]
    df = pd.DataFrame({"text": short, "route": "llm", "source": "cfpb", "intent": "complaint"})
    df.to_csv(INTERIM / "cfpb.csv", index=False)
    print(f"wrote {len(df)} complaint rows")


if __name__ == "__main__":
    main()
