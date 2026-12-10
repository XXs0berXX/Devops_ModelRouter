"""Improvement loop, step 2: compare @challenger with @production on shadow traffic and
move the "production" alias if the challenger wins (deploy/scripts/retrain.sh promote).

Win = on shadow messages that got a label (agent correction or thumbs up), the
challenger's accuracy is at least --min-gain above production's, with at least
--min-labelled such messages. Only models that passed the quality gate are ever
registered as @challenger (retrain.py), so the gate is already enforced.
The old production version keeps the alias "previous":  python promote.py --rollback

  python promote.py --dry-run
  python promote.py --shadow-csv exports/shadow.csv
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd
from common import REPORTS, load_params, write_json
from feedback_io import SHADOW_SQL, read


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
    r["production_acc"] = float((lab["production_route"] == lab["label"]).mean())
    r["challenger_acc"] = float((lab["challenger_route"] == lab["label"]).mean())
    win = r["challenger_acc"] >= r["production_acc"] + min_gain
    r["decision"] = "promote" if win else "keep"
    r["reason"] = (
        f"challenger {r['challenger_acc']:.3f} vs production {r['production_acc']:.3f}"
        f" (min gain {min_gain})"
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

    name = load_params()["mlflow"]["model_name"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--shadow-csv")
    ap.add_argument("--min-labelled", type=int, default=100)
    ap.add_argument("--min-gain", type=float, default=0.0)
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
