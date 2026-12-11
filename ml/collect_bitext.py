"""Stage: Bitext retail-banking customer messages mapped to routes.

Source: Hugging Face bitext/Bitext-retail-banking-llm-chatbot-training-dataset,
licence CDLA-Sharing 1.0 (Bitext Innovations). The CSV (24 MB) is downloaded once and
cached in data/raw/ (not committed). Only the "instruction" (customer message) column
is used, never the generated responses.

Only intents in route_map.BITEXT_ROUTE_MAP are kept, data.bitext_per_intent rows each
(seeded); 0 disables the source. The dataset marks some inserted words as <word>; the
brackets are removed so the model never learns them. Rows with {{placeholders}} would
be dropped (this version has none).
Output: data/interim/bitext.csv  (text, route, source, intent)
"""

from __future__ import annotations

import re

import pandas as pd
import requests
from common import INTERIM, RAW, ensure_dirs, load_params
from route_map import BITEXT_ROUTE_MAP

URL = (
    "https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset"
    "/resolve/main/bitext-retail-banking-llm-chatbot-training-dataset.csv"
)


def _load() -> pd.DataFrame:
    path = RAW / "bitext_retail_banking.csv"
    if not path.exists():
        print(f"downloading Bitext retail banking -> {path}")
        r = requests.get(URL, timeout=300)
        r.raise_for_status()
        path.write_bytes(r.content)
    return pd.read_csv(path)


def clean(text: str) -> str:
    text = re.sub(r"<([^<>]{1,30})>", r"\1", str(text))  # "<fucking>" -> "fucking"
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    ensure_dirs()
    params = load_params()
    p, seed = params["data"], params["seed"]
    n = int(p.get("bitext_per_intent") or 0)
    out = INTERIM / "bitext.csv"
    if n <= 0:
        pd.DataFrame(columns=["text", "route", "source", "intent"]).to_csv(out, index=False)
        print("Bitext disabled (bitext_per_intent is 0)")
        return

    df = _load().rename(columns={"instruction": "text"})
    df = df[df["intent"].isin(BITEXT_ROUTE_MAP)]
    df = df[~df["text"].astype(str).str.contains(r"\{\{", regex=True)]
    df["text"] = df["text"].map(clean)
    lens = df["text"].str.len()
    df = df[(lens >= p["min_chars"]) & (lens <= p["max_chars"])]
    df = df.drop_duplicates("text").sample(frac=1, random_state=seed).groupby("intent").head(n)
    df["route"] = df["intent"].map(BITEXT_ROUTE_MAP)
    df["source"] = "bitext"
    df[["text", "route", "source", "intent"]].to_csv(out, index=False)
    print(f"wrote {len(df)} rows -> {out}\n{df['route'].value_counts().to_string()}")


if __name__ == "__main__":
    main()
