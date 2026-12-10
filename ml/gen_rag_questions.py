"""Stage: RAG questions from Rahbar Bank's own documents -> route "rag".

Template-based and seeded, so DVC can reproduce it exactly. Topics live in
data/seeds/rag_topics.yaml and follow the documents in rag/docs. No chat noise here
(it used to lowercase and drop "?" on rag rows only): label.py adds it to every route.
Output: data/interim/rag_questions.csv
"""

from __future__ import annotations

import random

import pandas as pd
import yaml
from common import INTERIM, SEEDS, ensure_dirs, load_params, normalize


def generate(seeds: dict, n: int, rng: random.Random) -> list[str]:
    out, seen = [], set()
    attempts = 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        if rng.random() < 0.2:
            q = rng.choice(seeds["islamic_templates"]).format(
                topic=rng.choice(seeds["islamic_topics"]), prod=rng.choice(seeds["products"])
            )
        else:
            q = rng.choice(seeds["templates"]).format(
                attr=rng.choice(seeds["attributes"]), prod=rng.choice(seeds["products"])
            )
        if normalize(q) not in seen:
            seen.add(normalize(q))
            out.append(q)
    return out


def main() -> None:
    ensure_dirs()
    params = load_params()
    seeds = yaml.safe_load((SEEDS / "rag_topics.yaml").read_text())
    qs = generate(seeds, params["data"]["rag_n"], random.Random(params["seed"]))
    pd.DataFrame(
        {"text": qs, "route": "rag", "source": "rag_gen", "intent": "product_question"}
    ).to_csv(INTERIM / "rag_questions.csv", index=False)
    print(f"wrote {len(qs)} RAG questions")


if __name__ == "__main__":
    main()
