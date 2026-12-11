"""Stage: merge all labelled sources into one table.

Sources: Banking77, CFPB complaints, CLINC150, Bitext, RAG questions, handoff examples, and the
feedback corrections exported by retrain.py (data/feedback/corrections.csv).
Route-neutral chat noise (augment.py) is added to the base rows of every route alike, for
TRAINING only: "text" is the augmented message, "text_orig" the original, which is what
every evaluation scores on. Agent corrections are real messages and stay as they are.
Corrections from agents override any earlier label for the same text.
Output: data/labelled.csv  (text, text_orig, route, source, intent)
"""

from __future__ import annotations

import augment
import pandas as pd
from common import CORRECTIONS, INTERIM, LABELLED, ensure_dirs, load_params, normalize

SOURCES = [
    "banking77.csv",
    "cfpb.csv",
    "clinc.csv",
    "bitext.csv",
    "rag_questions.csv",
    "handoff.csv",
]


def main() -> None:
    ensure_dirs()
    params = load_params()
    base = pd.concat([pd.read_csv(INTERIM / s) for s in SOURCES], ignore_index=True)
    base["text"] = base["text"].astype(str).str.strip()
    base["text_orig"] = base["text"]
    frames = [augment.augment(base, params["data"]["augment"], params["seed"])]
    if CORRECTIONS.exists():
        fb = pd.read_csv(CORRECTIONS)
        if len(fb):
            fb = fb.assign(source="feedback", intent="agent_correction", text_orig=fb["text"])[
                ["text", "text_orig", "route", "source", "intent"]
            ]
            frames.append(fb)
            print(f"adding {len(fb)} feedback corrections")
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].astype(str).str.strip()
    df["key"] = df["text_orig"].map(normalize)  # one row per original message
    # last one wins, and feedback comes last -> agent corrections override
    df = df.drop_duplicates("key", keep="last").drop(columns="key")
    df.to_csv(LABELLED, index=False)
    print(f"labelled: {len(df)} rows\n{df.groupby(['route', 'source']).size().to_string()}")


if __name__ == "__main__":
    main()
