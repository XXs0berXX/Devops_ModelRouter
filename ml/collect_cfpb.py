"""Stage: complaint narratives from the public CFPB complaint database -> route "llm".

Preferred: download a CSV export once from
  https://www.consumerfinance.gov/data-research/consumer-complaints/
(filter: has narrative, product = checking/savings, credit/prepaid card, money transfer)
and save it as ml/data/raw/cfpb_complaints.csv. Then this stage is fully offline.
Fallback: the public search API (needs internet).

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
import requests
from common import INTERIM, RAW, ensure_dirs, load_params, set_seed

API = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
PRODUCTS = [
    "Checking or savings account",
    "Credit card or prepaid card",
    "Money transfer, virtual currency, or money service",
]
NARRATIVE_COLS = ["Consumer complaint narrative", "complaint_what_happened"]


def _from_csv() -> pd.Series | None:
    path = RAW / "cfpb_complaints.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, low_memory=False)
    col = next(c for c in NARRATIVE_COLS if c in df.columns)
    if "Product" in df.columns:
        df = df[df["Product"].isin(PRODUCTS)]
    return df[col].dropna()


def _from_api(n: int) -> pd.Series:
    texts = []
    for product in PRODUCTS:
        r = requests.get(
            API,
            params={
                "has_narrative": "true",
                "product": product,
                "size": n,
                "format": "json",
                "no_aggs": "true",
            },
            timeout=60,
        )
        r.raise_for_status()
        hits = r.json()
        hits = hits.get("hits", {}).get("hits", hits) if isinstance(hits, dict) else hits
        texts += [h["_source"].get("complaint_what_happened", "") for h in hits]
    s = pd.Series(texts)
    s.to_frame("complaint_what_happened").to_csv(RAW / "cfpb_complaints.csv", index=False)
    return s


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
        help="write an empty file instead of failing when the API is unreachable",
    )
    args = ap.parse_args(argv)
    ensure_dirs()
    params = load_params()
    p = params["data"]
    set_seed(params["seed"])
    rng = random.Random(params["seed"])

    texts = _from_csv()
    if texts is None:
        print("no raw/cfpb_complaints.csv, using the CFPB API")
        try:
            texts = _from_api(p["cfpb_n"])
        except (requests.RequestException, KeyError, ValueError) as e:
            if not args.allow_fail:
                raise
            print(f"WARNING: CFPB API failed ({e}); continuing without CFPB complaints")
            texts = pd.Series([], dtype=str)

    texts = texts.drop_duplicates().sample(frac=1, random_state=params["seed"])
    short = [shorten(t, rng, p["max_chars"]) for t in texts]
    short = [t for t in short if len(t) >= 20][: p["cfpb_n"]]
    df = pd.DataFrame({"text": short, "route": "llm", "source": "cfpb", "intent": "complaint"})
    df.to_csv(INTERIM / "cfpb.csv", index=False)
    print(f"wrote {len(df)} complaint rows")


if __name__ == "__main__":
    main()
