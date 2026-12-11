"""Stage: CLINC150 banking / credit-card intents and out-of-scope queries.

Source: Hugging Face clinc/clinc_oos, config "plus" (the most out-of-scope examples),
licence CC BY 3.0 (Larson et al., 2019, "An Evaluation Dataset for Intent Classification
and Out-of-Scope Prediction"). The parquet files are downloaded once and cached in
data/raw/ (not committed). All three of its splits are pooled: they are new training data
for us, our own test split is made later by split.py.

Only intents in route_map.CLINC150_ROUTE_MAP are kept, data.clinc_per_intent rows each
(seeded), plus data.clinc_oos_n out-of-scope queries -> handoff. 0 disables a part.
Output: data/interim/clinc.csv  (text, route, source, intent)
"""

from __future__ import annotations

import json

import pandas as pd
import pyarrow.parquet as pq
import requests
from common import INTERIM, RAW, ensure_dirs, load_params
from route_map import CLINC150_ROUTE_MAP

URL = "https://huggingface.co/datasets/clinc/clinc_oos/resolve/main/plus/{split}-00000-of-00001.parquet"
SPLITS = ["train", "validation", "test"]


def _load(split: str) -> pd.DataFrame:
    path = RAW / f"clinc_plus_{split}.parquet"
    if not path.exists():
        print(f"downloading CLINC150 plus/{split} -> {path}")
        r = requests.get(URL.format(split=split), timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    table = pq.read_table(path)
    # intent is a ClassLabel: its names are in the Hugging Face schema metadata
    hf = json.loads(table.schema.metadata[b"huggingface"])
    names = hf["info"]["features"]["intent"]["names"]
    df = table.to_pandas()
    df["intent"] = df["intent"].map(lambda i: names[i])
    return df


def main() -> None:
    ensure_dirs()
    params = load_params()
    p, seed = params["data"], params["seed"]
    per_intent, oos_n = int(p.get("clinc_per_intent") or 0), int(p.get("clinc_oos_n") or 0)
    out = INTERIM / "clinc.csv"
    if per_intent <= 0 and oos_n <= 0:
        pd.DataFrame(columns=["text", "route", "source", "intent"]).to_csv(out, index=False)
        print("CLINC150 disabled (clinc_per_intent and clinc_oos_n are 0)")
        return

    df = pd.concat([_load(s) for s in SPLITS], ignore_index=True)
    df = df[df["intent"].isin(CLINC150_ROUTE_MAP)]
    df = df.sample(frac=1, random_state=seed)
    parts = []
    if per_intent > 0:
        parts.append(df[df["intent"] != "oos"].groupby("intent").head(per_intent))
    if oos_n > 0:
        parts.append(df[df["intent"] == "oos"].head(oos_n))
    df = pd.concat(parts)
    df["route"] = df["intent"].map(CLINC150_ROUTE_MAP)
    df["source"] = "clinc150"
    df[["text", "route", "source", "intent"]].to_csv(out, index=False)
    print(f"wrote {len(df)} rows -> {out}\n{df['route'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
