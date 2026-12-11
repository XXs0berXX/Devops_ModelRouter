"""Stage: unclear, abusive and "talk to a human" messages -> route "handoff".

Every seed phrase in data/seeds/handoff_seeds.yaml (each list is a category) becomes one
row, in its own wording. Chat noise (greetings, "please", "asap", casing, punctuation) is
NOT added here: label.py adds it to every route alike (augment.py), so it cannot become a
handoff marker. Add real examples to the seeds file as the team writes them, never from
the team test set.
Output: data/interim/handoff.csv
"""

from __future__ import annotations

import pandas as pd
import yaml
from common import INTERIM, SEEDS, ensure_dirs, normalize


def generate(seeds: dict) -> list[tuple[str, str]]:
    """(text, category) for every distinct seed phrase."""
    out, seen = [], set()
    for category, phrases in seeds.items():
        for s in phrases:
            if normalize(s) not in seen:
                seen.add(normalize(s))
                out.append((s, category))
    return out


def main() -> None:
    ensure_dirs()
    seeds = yaml.safe_load((SEEDS / "handoff_seeds.yaml").read_text(encoding="utf-8"))
    rows = generate(seeds)
    pd.DataFrame(
        {
            "text": [r[0] for r in rows],
            "route": "handoff",
            "source": "handoff_gen",
            "intent": [r[1] for r in rows],
        }
    ).to_csv(INTERIM / "handoff.csv", index=False)
    print(f"wrote {len(rows)} handoff rows")


if __name__ == "__main__":
    main()
