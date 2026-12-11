"""split.py: a row's split must not change when other rows are added."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import split  # noqa: E402


def test_split_is_stable_when_rows_are_added():
    base = pd.Series([f"message number {i}" for i in range(2000)])
    before = split.assign(base, 0.15, 0.15, seed=42)
    grown = pd.concat(
        [base, pd.Series([f"new feedback {i}" for i in range(500)])], ignore_index=True
    )
    after = split.assign(grown, 0.15, 0.15, seed=42)
    assert (after.iloc[: len(base)].to_numpy() == before.to_numpy()).all()


def test_feedback_rows_only_go_to_train(tmp_path, monkeypatch):
    rows = [(f"base message {i}", "slm", "banking77") for i in range(400)]
    rows += [(f"agent correction {i}", "rag", "feedback") for i in range(400)]
    labelled = tmp_path / "labelled.csv"
    pd.DataFrame(rows, columns=["text", "route", "source"]).to_csv(labelled, index=False)
    processed = tmp_path / "processed"
    processed.mkdir()
    monkeypatch.setattr(split, "LABELLED", labelled)
    monkeypatch.setattr(split, "PROCESSED", processed)
    monkeypatch.setattr(split, "TEAM", tmp_path / "no_team")
    monkeypatch.setattr(split, "ensure_dirs", lambda: None)
    split.main()
    for name in ("val", "test"):
        part = pd.read_csv(processed / f"{name}.csv")
        assert len(part) > 0 and (part["source"] != "feedback").all()
    train = pd.read_csv(processed / "train.csv")
    assert (train["source"] == "feedback").sum() == 400


def test_split_sizes_and_normalisation():
    texts = pd.Series([f"text {i}" for i in range(10000)])
    part = split.assign(texts, 0.15, 0.15, seed=42).value_counts(normalize=True)
    assert abs(part["test"] - 0.15) < 0.02 and abs(part["val"] - 0.15) < 0.02
    # same text up to case and spacing -> same split (so duplicates cannot straddle splits)
    assert split.bucket("Block  my Card", 42) == split.bucket("block my card", 42)
    assert split.bucket("block my card", 42) != split.bucket("block my card", 7)
