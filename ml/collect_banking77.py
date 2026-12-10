"""Stage: collect Banking77 and map each intent to a route.

Reads ml/data/raw/banking77_{train,test}.csv if present, otherwise downloads them
(PolyAI public CSVs, columns: text, category) and caches them in raw/.
Keeps data.banking77_per_intent rows per intent (seeded), so no route is swamped.
Output: data/interim/banking77.csv  (text, route, source, intent)
"""

from __future__ import annotations

import sys

import pandas as pd
from common import INTERIM, RAW, ensure_dirs, load_params
from route_map import BANKING77_ROUTE_MAP


def _load(split: str, url: str) -> pd.DataFrame:
    path = RAW / f"banking77_{split}.csv"
    if not path.exists():
        print(f"downloading Banking77 {split} -> {path}")
        pd.read_csv(url).to_csv(path, index=False)
    return pd.read_csv(path)


def main() -> None:
    ensure_dirs()
    params = load_params()
    p = params["data"]
    df = pd.concat(
        [_load("train", p["banking77_url_train"]), _load("test", p["banking77_url_test"])]
    )
    df = df.rename(columns={"category": "intent"})
    lens = df["text"].str.len()  # validate.py rejects anything outside these bounds
    df = df[(lens >= p["min_chars"]) & (lens <= p["max_chars"])]
    n = p.get("banking77_per_intent")
    if n:  # shuffle, then keep the first n per intent (works on pandas 2 and 3)
        df = df.sample(frac=1, random_state=params["seed"]).groupby("intent").head(n)

    unmapped = sorted(set(df["intent"]) - set(BANKING77_ROUTE_MAP))
    if unmapped:
        sys.exit(f"unmapped Banking77 intents: {unmapped}")

    df["route"] = df["intent"].map(BANKING77_ROUTE_MAP)
    df["source"] = "banking77"
    out = INTERIM / "banking77.csv"
    df[["text", "route", "source", "intent"]].to_csv(out, index=False)
    print(f"wrote {len(df)} rows -> {out}\n{df['route'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
