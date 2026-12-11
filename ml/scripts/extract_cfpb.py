"""Build data/raw/cfpb_complaints.csv from the CFPB consumer-complaint narratives archive.

The CFPB search API and the live bulk file no longer publish narratives; they are only in
the archive (official CFPB, FOIA reading room):
  https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/
The committed CSV was built from CCDB_Export_19_June_2026.zip (18.7 MB):
  https://files.consumerfinance.gov/f/documents/CCDB_Export_19_June_2026.zip

Products: checking/savings, credit card, prepaid card and money transfer (not virtual
currency); seeded sample of 700 / 700 / 600 narratives. Each narrative is stored already
shortened by collect_cfpb.shorten() (first 1-3 sentences, <= data.max_chars) so the file
stays well under the 1 MB pre-commit limit.

Usage (from ml/):  python scripts/extract_cfpb.py PATH/TO/CCDB_Export_19_June_2026.zip
"""

from __future__ import annotations

import random
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collect_cfpb import shorten  # noqa: E402
from common import RAW, ensure_dirs, load_params  # noqa: E402

SOURCE_ZIP = "CCDB_Export_19_June_2026.zip"
GROUPS = {  # our product group -> CFPB product names (2026 names, then the older combined one)
    "checking_savings": ["Checking or savings account"],
    "card": ["Credit card", "Prepaid card", "Credit card or prepaid card"],
    "money_transfer": ["Money transfer, virtual currency, or money service"],
}
PER_GROUP = {"checking_savings": 700, "card": 700, "money_transfer": 600}
NARR = "Consumer complaint narrative"


def main(zip_path: str) -> None:
    ensure_dirs()
    params = load_params()
    seed, max_chars = params["seed"], params["data"]["max_chars"]
    z = zipfile.ZipFile(zip_path)
    cols = ["Product", "Sub-product", "Complaint ID", NARR]
    df = pd.read_csv(z.open(z.namelist()[0]), usecols=cols, low_memory=False)
    df = df[df[NARR].notna() & (df[NARR].str.strip().str.len() > 0)]
    df = df[df["Sub-product"] != "Virtual currency"]

    parts = []
    for group, products in GROUPS.items():
        g = df[df["Product"].isin(products)]
        parts.append(g.sample(n=min(PER_GROUP[group], len(g)), random_state=seed))
    out = pd.concat(parts).sort_values("Complaint ID")

    rng = random.Random(seed)
    out["text"] = [shorten(t, rng, max_chars) for t in out[NARR]]
    out = out[out["text"].str.len() >= 20]
    out = out[["Complaint ID", "Product", "Sub-product", "text"]]
    path = RAW / "cfpb_complaints.csv"
    out.to_csv(path, index=False)
    print(f"wrote {len(out)} rows, {path.stat().st_size / 1e6:.2f} MB -> {path}")
    print(out["Product"].value_counts().to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
