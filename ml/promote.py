"""Improvement loop, step 2: compare @challenger with @production on shadow traffic and
move the "production" alias if the challenger wins (deploy/scripts/retrain.sh promote).

Win = on shadow messages that got a label (agent correction or thumbs up), the
challenger's accuracy is at least --min-gain above production's, with at least
--min-labelled such messages (defaults in params.yaml: promote). The report also gives a
paired bootstrap 95% CI of the accuracy difference (challenger - production); it is
reported, not used by the decision. With ~100 labelled messages it cannot show a
significant difference: for live use, params.yaml recommends 300-500 labelled messages
and a CI lower bound > 0 before promoting. Only models that passed the quality gate are ever
registered as @challenger (retrain.py), so the gate is already enforced.
The old production version keeps the alias "previous":  python promote.py --rollback

  python promote.py --dry-run
  python promote.py --shadow-csv exports/shadow.csv
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from common import REPORTS, load_params, write_json
from feedback_io import SHADOW_SQL, read


def paired_bootstrap_ci(
    prod_right: np.ndarray, chal_right: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> tuple[float, float]:
    """95% CI of accuracy(challenger) - accuracy(production) on the same messages,
    resampling messages with replacement (paired: both models on each draw)."""
    diff = chal_right.astype(float) - prod_right.astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_exact_p(only_chal: int, only_prod: int) -> float:
    """Two-sided exact McNemar p-value from the discordant messages. With very few of them
    the bootstrap CI degenerates (2 discordant, both for the challenger -> [0, x]); this
    says how likely such a split is by chance."""
    from math import comb

    n, k = only_chal + only_prod, min(only_chal, only_prod)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def compare(shadow: pd.DataFrame, min_labelled: int, min_gain: float) -> dict:
    lab = shadow[shadow["label"].notna()]
    same = shadow["production_route"] == shadow["challenger_route"]
    r = {
        "shadow_rows": len(shadow),
        "labelled": len(lab),
        "agreement": float(same.mean()) if len(shadow) else None,
    }
    if len(lab) < min_labelled:
        r.update(decision="wait", reason=f"only {len(lab)} labelled shadow messages")
        return r
    prod_right = (lab["production_route"] == lab["label"]).to_numpy()
    chal_right = (lab["challenger_route"] == lab["label"]).to_numpy()
    r["production_acc"] = float(prod_right.mean())
    r["challenger_acc"] = float(chal_right.mean())
    lo, hi = paired_bootstrap_ci(prod_right, chal_right)
    r["difference"] = r["challenger_acc"] - r["production_acc"]
    r["difference_ci95"] = [round(lo, 4), round(hi, 4)]
    r["significant"] = None  # set below from the CI and McNemar; reported only
    r["messages_only_challenger_right"] = int((chal_right & ~prod_right).sum())
    r["messages_only_production_right"] = int((prod_right & ~chal_right).sum())
    r["mcnemar_p"] = round(
        mcnemar_exact_p(r["messages_only_challenger_right"], r["messages_only_production_right"]),
        4,
    )
    r["significant"] = bool(lo > 0 and r["mcnemar_p"] < 0.05)
    win = r["challenger_acc"] >= r["production_acc"] + min_gain
    r["decision"] = "promote" if win else "keep"
    r["reason"] = (
        f"challenger {r['challenger_acc']:.3f} vs production {r['production_acc']:.3f}"
        f" (min gain {min_gain}); difference {r['difference']:+.3f}, paired bootstrap 95% CI "
        f"[{lo:+.3f}, {hi:+.3f}], McNemar p {r['mcnemar_p']:.3f}"
        + ("" if lo > 0 and r["mcnemar_p"] < 0.05 else ", not significant")
    )
    return r


def rollback(client, name: str) -> int:
    """@production -> @previous. The rolled-back version also loses @challenger, so the
    next `promote` cannot put it straight back; only a new retrain makes a new challenger."""
    aliases = client.get_registered_model(name).aliases
    if "previous" not in aliases:
        print("nothing to roll back to: no @previous version")
        return 1
    prev, bad = str(aliases["previous"]), str(aliases.get("production"))
    client.set_registered_model_alias(name, "production", prev)
    client.delete_registered_model_alias(name, "previous")
    if str(aliases.get("challenger")) == bad:
        client.delete_registered_model_alias(name, "challenger")
    client.set_model_version_tag(name, bad, "rolled_back", "true")
    print(f"rolled back: production v{bad} -> v{prev}; v{bad} tagged rolled_back, not a challenger")
    write_json(REPORTS / "promotion.json", {"decision": "rollback", "from": bad, "to": prev})
    return 0


def main(argv=None) -> int:
    from mlflow import MlflowClient

    params = load_params()
    name = params["mlflow"]["model_name"]
    cfg = params.get("promote", {})
    ap = argparse.ArgumentParser()
    ap.add_argument("--shadow-csv")
    ap.add_argument("--min-labelled", type=int, default=int(cfg.get("min_labelled", 100)))
    ap.add_argument("--min-gain", type=float, default=float(cfg.get("min_gain", 0.0)))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    args = ap.parse_args(argv)
    client = MlflowClient()

    if args.rollback:
        return rollback(client, name)

    aliases = client.get_registered_model(name).aliases
    if "challenger" not in aliases or "production" not in aliases:
        print(f"no @challenger/@production pair to compare ({sorted(aliases)}); nothing to do")
        return 0
    chal = client.get_model_version_by_alias(name, "challenger")
    prod = client.get_model_version_by_alias(name, "production")
    if chal.version == prod.version:
        print(f"challenger v{chal.version} is already production; nothing to do")
        return 0

    shadow = read(SHADOW_SQL, {"version": f"{name}:v{chal.version}"}, args.shadow_csv)
    r = compare(shadow, args.min_labelled, args.min_gain)
    r.update(challenger=chal.version, production=prod.version)
    print(json.dumps(r, indent=2))
    if r["decision"] == "promote" and not args.dry_run:
        client.set_registered_model_alias(name, "previous", prod.version)
        client.set_registered_model_alias(name, "production", chal.version)
        print(
            f"PROMOTED v{chal.version} to production (previous = v{prod.version}); "
            "the gateway picks it up on its next model reload"
        )
    write_json(REPORTS / "promotion.json", r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
