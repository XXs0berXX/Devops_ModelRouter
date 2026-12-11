"""Stage: data checks. Fails the pipeline (exit 1) on any problem.

Checks: required columns, no empty text, labels in ROUTES, text length bounds,
no duplicate text, every route has enough examples, team test set is valid.
Output: reports/data_validation.json
"""

from __future__ import annotations

import sys

import pandas as pd
from common import LABELLED, REPORTS, ROUTES, TEAM, load_params, normalize, write_json

MIN_PER_ROUTE = 150


def check(df: pd.DataFrame, name: str, p: dict, min_per_route: int) -> list[str]:
    errors = []
    missing = {"text", "route"} - set(df.columns)
    if missing:
        return [f"{name}: missing columns {missing}"]
    if df["text"].isna().any() or (df["text"].astype(str).str.strip() == "").any():
        errors.append(f"{name}: empty text rows")
    bad = sorted(set(df["route"]) - set(ROUTES))
    if bad:
        errors.append(f"{name}: unknown routes {bad}")
    lens = df["text"].astype(str).str.len()
    if (lens < p["min_chars"]).any():
        errors.append(
            f"{name}: {(lens < p['min_chars']).sum()} texts shorter than {p['min_chars']}"
        )
    if (lens > p["max_chars"]).any():
        errors.append(f"{name}: {(lens > p['max_chars']).sum()} texts longer than {p['max_chars']}")
    dups = df["text"].map(normalize).duplicated().sum()
    if dups:
        errors.append(f"{name}: {dups} duplicate texts")
    counts = df["route"].value_counts()
    for r in ROUTES:
        if counts.get(r, 0) < min_per_route:
            errors.append(f"{name}: route '{r}' has {counts.get(r, 0)} rows (< {min_per_route})")
    return errors


def main() -> None:
    p = load_params()["data"]
    df = pd.read_csv(LABELLED)
    errors = check(df, "labelled", p, MIN_PER_ROUTE)

    team_path = TEAM / "test_messages.csv"
    team = pd.read_csv(team_path) if team_path.exists() else pd.DataFrame(columns=["text", "route"])
    if len(team):
        errors += check(team, "team_test", p, min_per_route=1)
    else:
        print("WARNING: team test set is empty; fill data/team/test_messages.csv")

    report = {
        "rows": len(df),
        "per_route": df["route"].value_counts().to_dict(),
        "team_test_rows": len(team),
        "errors": errors,
    }
    write_json(REPORTS / "data_validation.json", report)
    if errors:
        print("DATA VALIDATION FAILED:\n  " + "\n  ".join(errors))
        sys.exit(1)
    print(f"data OK: {report['per_route']}")


if __name__ == "__main__":
    main()
