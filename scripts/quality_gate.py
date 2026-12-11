#!/usr/bin/env python3
"""CI quality gate for the router model.

Contract with ml/ (Rejaa):
    python ml/evaluate.py --output <path>
writes a JSON file like
    {"model_version": "router-v3", "macro_f1": 0.91,
     "production_macro_f1": 0.90, "auto_route_precision": 0.96}
(`production_macro_f1` and `auto_route_precision` may be null).

The gate fails CI if macro-F1 is below `min_macro_f1`, worse than Production by
more than `max_drop_vs_production`, or auto-route precision is below
`min_auto_route_precision` (all in ml/quality_gate.yaml).

Until ml/evaluate.py exists the gate runs in stub mode: it passes with a warning,
as agreed in the plan ("CI step that only checks the script runs").
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
EVALUATE = ROOT / "ml" / "evaluate.py"
CONFIG = ROOT / "ml" / "quality_gate.yaml"


def check(metrics: dict, cfg: dict) -> list[str]:
    """Return a list of failure messages (empty = pass)."""
    failures = []
    f1 = metrics.get("macro_f1")
    if f1 is None:
        return ["metrics have no macro_f1"]
    if f1 < cfg["min_macro_f1"]:
        failures.append(f"macro-F1 {f1:.4f} < minimum {cfg['min_macro_f1']:.4f}")
    prod = metrics.get("production_macro_f1")
    if prod is not None and f1 < prod - cfg.get("max_drop_vs_production", 0.0):
        failures.append(f"macro-F1 {f1:.4f} is worse than Production {prod:.4f}")
    prec = metrics.get("auto_route_precision")
    min_prec = cfg.get("min_auto_route_precision")
    if prec is not None and min_prec is not None and prec < min_prec:
        failures.append(f"auto-route precision {prec:.4f} < {min_prec:.4f}")
    return failures


def summary(lines: list[str]) -> None:
    print("\n".join(lines))
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as fh:
            fh.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--metrics", type=Path, help="use an existing metrics JSON file")
    ap.add_argument("--output", type=Path, default=ROOT / "ml" / "reports" / "metrics.json")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(CONFIG.read_text())

    if args.metrics is None:
        if not EVALUATE.exists():
            summary(
                [
                    "## Router quality gate",
                    "> **Stub mode**: `ml/evaluate.py` does not exist yet, so the gate passes.",
                ]
            )
            print("::warning::quality gate in stub mode (ml/evaluate.py missing)")
            return 0
        args.output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(  # noqa: S603 - fixed script path
            [sys.executable, str(EVALUATE), "--output", str(args.output)], check=True, cwd=ROOT
        )
        args.metrics = args.output

    metrics = json.loads(args.metrics.read_text())
    failures = check(metrics, cfg)
    rows = [
        "## Router quality gate",
        f"Model: `{metrics.get('model_version', '?')}`",
        "",
        "| metric | value | requirement |",
        "|---|---|---|",
        f"| macro-F1 | {metrics.get('macro_f1')} | >= {cfg['min_macro_f1']} |",
        f"| Production macro-F1 | {metrics.get('production_macro_f1')} | "
        f"not worse by more than {cfg.get('max_drop_vs_production', 0.0)} |",
        f"| auto-route precision | {metrics.get('auto_route_precision')} | "
        f">= {cfg.get('min_auto_route_precision')} |",
        "",
        "**FAILED**: " + "; ".join(failures) if failures else "**PASSED**",
    ]
    summary(rows)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
