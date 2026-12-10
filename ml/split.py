"""Stage: stratified train / val / test split, plus the team test set.

The team's hand-written messages are a separate, never-trained test set. Any
labelled row whose text matches a team message is dropped (no leakage).
Outputs: data/processed/{train,val,test,team_test}.csv
"""

from __future__ import annotations

import pandas as pd
from common import LABELLED, PROCESSED, TEAM, ensure_dirs, load_params, normalize
from sklearn.model_selection import train_test_split


def main() -> None:
    ensure_dirs()
    params = load_params()
    s, seed = params["split"], params["seed"]
    df = pd.read_csv(LABELLED)

    team_path = TEAM / "test_messages.csv"
    team = (
        pd.read_csv(team_path)
        if team_path.exists()
        else pd.DataFrame(columns=["text", "route", "author"])
    )
    team_keys = set(team["text"].map(normalize))
    before = len(df)
    df = df[~df["text"].map(normalize).isin(team_keys)]
    if before - len(df):
        print(f"dropped {before - len(df)} rows that match the team test set")

    train, rest = train_test_split(
        df, test_size=s["val_size"] + s["test_size"], stratify=df["route"], random_state=seed
    )
    val, test = train_test_split(
        rest,
        test_size=s["test_size"] / (s["val_size"] + s["test_size"]),
        stratify=rest["route"],
        random_state=seed,
    )
    for name, part in [("train", train), ("val", val), ("test", test), ("team_test", team)]:
        part.to_csv(PROCESSED / f"{name}.csv", index=False)
        print(f"{name}: {len(part)}")


if __name__ == "__main__":
    main()
