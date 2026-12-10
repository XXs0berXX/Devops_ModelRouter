"""Quality-gate check used by retrain.py inside the trainer image.

Same rules and thresholds (quality_gate.yaml) as scripts/quality_gate.py, which
CI runs; scripts/ is not in the trainer's build context, so the check lives here too.
Keep the two in step.
"""

from __future__ import annotations

import behaviour


def check(metrics: dict, cfg: dict) -> list[str]:
    """Return failure messages (empty list = pass)."""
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


def behaviour_regressions(candidate, production) -> dict:
    """behaviour.live_regressions with each model's own tau (from its meta). retrain.py
    only; CI has no production model and runs tests/test_behaviour.py instead."""
    if production is None:
        return {
            "regressions": [],
            "lost_confident": [],
            "new_confident_errors": [],
            "counted_confident": 0,
            "counted_unclear": 0,
        }
    return behaviour.live_regressions(candidate, production, _tau(candidate), _tau(production))


def _tau(model) -> float:
    tau = model.meta.get("tau")
    if tau is None:
        raise ValueError(f"{model.version}: no tau in its meta/tags")
    return float(tau)
