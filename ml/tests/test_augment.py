"""augment.py: chat noise is route-neutral, deterministic and in place."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import augment  # noqa: E402
import gen_handoff  # noqa: E402

CFG = {"affix_rate": 0.3, "lower_rate": 0.15, "drop_punct_rate": 0.15}
AFFIXES = {"prefixes": ["", "Hi, "], "suffixes": ["", " please"]}


def _frame(n=4000):
    routes = ["slm", "rag", "llm", "handoff"]
    return pd.DataFrame(
        {
            "text": [f"Message number {i}, about my account." for i in range(n)],
            "route": [routes[i % 4] for i in range(n)],
            "source": "x",
            "intent": "y",
        }
    )


def test_same_noise_rate_for_every_route():
    df = _frame(20000)  # 5,000 per route: sampling noise ~0.006
    out = augment.augment(df, CFG, seed=42, affixes=AFFIXES)
    assert len(out) == len(df)  # in place, no extra copies
    rates = (out["text"] != df["text"]).groupby(df["route"]).mean()
    assert rates.max() - rates.min() < 0.03, rates.to_dict()
    # affixes alone (casing/punctuation off), so detection is exact
    affix_only = {"affix_rate": 0.3, "lower_rate": 0.0, "drop_punct_rate": 0.0}
    out = augment.augment(df, affix_only, seed=42, affixes=AFFIXES)
    affixed = out["text"].str.startswith("Hi, ") | out["text"].str.endswith(" please")
    by_route = affixed.groupby(df["route"]).mean()
    assert abs(by_route.mean() - 0.3 * 0.75) < 0.01  # P(at least one non-empty affix)
    assert by_route.max() - by_route.min() < 0.03, by_route.to_dict()


def test_deterministic_per_text_regardless_of_other_rows():
    df = _frame(200)
    a = augment.augment(df, CFG, seed=42, affixes=AFFIXES)
    b = augment.augment(df.iloc[::-1].reset_index(drop=True), CFG, seed=42, affixes=AFFIXES)
    assert dict(zip(df["text"], a["text"], strict=True)) == dict(
        zip(df["text"][::-1], b["text"], strict=True)
    )
    c = augment.augment(df, CFG, seed=7, affixes=AFFIXES)
    assert (a["text"] != c["text"]).any()


def test_zero_rates_change_nothing():
    df = _frame(100)
    zero = {"affix_rate": 0, "lower_rate": 0, "drop_punct_rate": 0}
    assert augment.augment(df, zero, seed=1, affixes=AFFIXES)["text"].equals(df["text"])


def test_handoff_seeds_carry_no_affixes():
    seeds = {"a": ["Talk to a person", "talk to a person"], "b": ["Close my account"]}
    rows = gen_handoff.generate(seeds)
    assert rows == [("Talk to a person", "a"), ("Close my account", "b")]
    affixes = augment.load_affixes()  # the shared affixes live in augment.yaml now
    assert set(affixes) == {"prefixes", "suffixes"} and "" in affixes["prefixes"]
