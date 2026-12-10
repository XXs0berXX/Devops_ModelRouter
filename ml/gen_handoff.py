"""Stage: unclear, abusive and "talk to a human" messages -> route "handoff".

Seed phrases (data/seeds/handoff_seeds.yaml) are combined with prefixes/suffixes and
light casing noise. Add real examples to the seeds file as the team writes them.
Output: data/interim/handoff.csv
"""

from __future__ import annotations

import random

import pandas as pd
import yaml
from common import INTERIM, SEEDS, ensure_dirs, load_params, normalize

CATEGORIES = ["explicit", "angry", "legal_or_risk", "vague"]


def generate(seeds: dict, n: int, rng: random.Random) -> list[tuple[str, str]]:
    out, seen = [], set()
    # every seed once first, so no seed is lost
    pool = [(c, s) for c in CATEGORIES for s in seeds[c]]
    for c, s in pool:
        seen.add(normalize(s))
        out.append((s, c))
    attempts = 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        c, s = rng.choice(pool)
        t = rng.choice(seeds["prefixes"]) + s + rng.choice(seeds["suffixes"])
        t = t.lower() if rng.random() < 0.3 else t
        if normalize(t) not in seen:
            seen.add(normalize(t))
            out.append((t, c))
    return out[:n]


def main() -> None:
    ensure_dirs()
    params = load_params()
    seeds = yaml.safe_load((SEEDS / "handoff_seeds.yaml").read_text())
    rows = generate(seeds, params["data"]["handoff_n"], random.Random(params["seed"]))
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
