"""Demo stand-in for the second human check: take the newest review_<time>.csv that
retrain.py --screen-only wrote, fill its decision column for every held label, and write
the reviewed file for retrain.py --confirmed-review. In the demo the reviewer knows the
truth: feedback_good.csv's held labels are right (confirm), feedback_bad.csv's are wrong
(reject). Live, an agent decides row by row.

Usage (from ml/, ML_STATE_DIR set):
  python demo/review.py --decision confirm --out reviewed.csv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ml/

import pandas as pd  # noqa: E402
from common import CORRECTIONS  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decision", choices=["confirm", "reject"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    files = sorted(CORRECTIONS.parent.glob("review_*.csv"))
    if not files:
        sys.exit(f"no review_*.csv in {CORRECTIONS.parent}")
    review = pd.read_csv(files[-1]).assign(decision=a.decision)
    review.to_csv(a.out, index=False)
    print(f"reviewer: {a.decision} {len(review)} held label(s) from {files[-1].name}")
    for _, r in review.head(5).iterrows():
        print(
            f"  {a.decision}: {r['text']!r} -> {r['route']} "
            f"(production said {r['production_route']} {r['production_confidence']})"
        )
    if len(review) > 5:
        print(f"  ... and {len(review) - 5} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
