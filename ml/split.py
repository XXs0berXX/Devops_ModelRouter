"""Stage: stable train / val / test split, plus the team test set.

Each row goes to train, val or test by a hash of its normalised text (salted with the
seed), not by a shuffle of the whole table. So a row stays in the same split when other
rows are added (feedback corrections, a new source). This matters for the improvement
loop: retrain.py compares the challenger with @production on the test split, and
@production must not have trained on any of those rows. With a reshuffling stratified
split, adding 32 feedback rows moved v1's training rows into the test split and made
@production look better than it is (0.957 instead of 0.918).

Feedback corrections (source "feedback") always go to train. Val and test hold curated
labels only, so the quality gate measures "no regression on trusted data". Agent labels
are unverified: in the test split, 112 deliberately wrong ones scored @production down
(0.926 -> 0.906) and let the model that learned them pass the gate. Whether new labels
help is what promote.py checks on labelled shadow traffic.

Sizes come from params.yaml (split.val_size / test_size); per-route proportions are
close to stratified at our data size, and validate.py still checks the route counts.

The team's hand-written messages are a separate, never-trained test set. Any
labelled row whose text matches a team message is dropped (no leakage).
Outputs: data/processed/{train,val,test,team_test}.csv
"""

from __future__ import annotations

import hashlib

import pandas as pd
from common import (
    LABELLED,
    PROCESSED,
    TEAM,
    ensure_dirs,
    load_params,
    normalize,
    original_text,
)


def bucket(text: str, seed: int) -> float:
    """Stable number in [0, 1) for a text: the same text always lands in the same split."""
    h = hashlib.sha256(f"{seed}:{normalize(text)}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def assign(texts: pd.Series, val_size: float, test_size: float, seed: int) -> pd.Series:
    u = texts.map(lambda t: bucket(t, seed))
    return pd.Series(
        ["test" if x < test_size else "val" if x < test_size + val_size else "train" for x in u],
        index=texts.index,
    )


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
    orig = original_text(df).map(normalize)
    df = df[~orig.isin(team_keys) & ~df["text"].map(normalize).isin(team_keys)]
    if before - len(df):
        print(f"dropped {before - len(df)} rows that match the team test set")

    # bucket by the ORIGINAL text: augmentation never moves a message between splits
    part = assign(original_text(df), s["val_size"], s["test_size"], seed)
    part[df["source"] == "feedback"] = "train"  # never let unverified labels grade a model
    for name in ("train", "val", "test"):
        df[part == name].to_csv(PROCESSED / f"{name}.csv", index=False)
        counts = df.loc[part == name, "route"].value_counts().to_dict()
        print(f"{name}: {int((part == name).sum())} {counts}")
    team.to_csv(PROCESSED / "team_test.csv", index=False)
    print(f"team_test: {len(team)}")


if __name__ == "__main__":
    main()
