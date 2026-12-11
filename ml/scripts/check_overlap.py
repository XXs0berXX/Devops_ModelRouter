"""Overlap between evaluation messages and everything the models train on.

Two checks per evaluation message, against the training corpus (data/labelled.csv: base
rows incl. generated seeds, original and augmented text, plus agent corrections), and,
optionally, extra CSVs that also feed training (e.g. demo/feedback_good.csv):
  exact : same text after common.normalize() (what split.py removes for the team set)
  near  : cosine similarity of character 3-5-gram TF-IDF vectors >= --near (default 0.8)

  cd ml && python scripts/check_overlap.py demo/shadow.csv --extra demo/feedback_good.csv
  cd ml && python scripts/check_overlap.py data/team/test_messages.csv --quiet

Exit 1 if any exact or near duplicate is found. --quiet prints numbers only (no texts),
for the frozen team set.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import LABELLED, normalize  # noqa: E402


def corpus(extra: list[str]) -> list[str]:
    df = pd.read_csv(LABELLED)
    texts = list(df["text"].astype(str))
    if "text_orig" in df.columns:
        texts += list(df["text_orig"].astype(str))
    for f in extra:
        texts += list(pd.read_csv(f)["text"].astype(str))
    return sorted(set(texts))


def max_similarity(texts: list[str], train: list[str]) -> tuple[np.ndarray, list[str]]:
    """For each text: highest cosine similarity to any training text, and that text."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    t = vec.fit_transform(train)
    q = vec.transform(texts)
    sims = (q @ t.T).tocsr()
    best = np.zeros(len(texts))
    nearest = [""] * len(texts)
    for i in range(len(texts)):
        row = sims.getrow(i)
        if row.nnz:
            j = row.indices[row.data.argmax()]
            best[i], nearest[i] = row.data.max(), train[j]
    return best, nearest


def check(path: str, extra: list[str], near: float, quiet: bool) -> dict:
    texts = list(pd.read_csv(path)["text"].astype(str))
    train = corpus(extra)
    keys = {normalize(t) for t in train}
    exact = [normalize(t) in keys for t in texts]
    sim, nearest = max_similarity(texts, train)
    result = {
        "file": path,
        "messages": len(texts),
        "training_texts": len(train),
        "exact_duplicates": int(sum(exact)),
        f"near_duplicates_ge_{near}": int((sim >= near).sum()),
        "max_similarity": round(float(sim.max()), 3),
        "median_similarity": round(float(np.median(sim)), 3),
    }
    print(result)
    if not quiet:
        for i in np.argsort(-sim):
            if sim[i] < near and not exact[i]:
                break
            print(f"  {sim[i]:.3f}  {texts[i]!r}\n         ~ {nearest[i]!r}")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--extra", nargs="*", default=[], help="more CSVs (text column) trained on")
    ap.add_argument("--near", type=float, default=0.8)
    ap.add_argument("--quiet", action="store_true", help="numbers only, no message texts")
    a = ap.parse_args(argv)
    r = check(a.file, a.extra, a.near, a.quiet)
    return 1 if r["exact_duplicates"] or r[f"near_duplicates_ge_{a.near}"] else 0


if __name__ == "__main__":
    sys.exit(main())
