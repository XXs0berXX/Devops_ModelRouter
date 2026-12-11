from __future__ import annotations

import os
from pathlib import Path

import yaml

from app.schemas import ChatRequest, Decision

# In the container POLICY_PATH is set to /policies/policy.yaml by compose.
# Locally this falls back to <repo>/policies/policy.yaml.
DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "policies" / "policy.yaml"
POLICY_PATH = os.getenv("POLICY_PATH", str(DEFAULT_POLICY))


class Policy:
    """The bank's rules. The router suggests; this decides."""

    def __init__(self, path: str = POLICY_PATH) -> None:
        self.path = path
        self._mtime = 0.0
        self._data: dict = {}
        self.reload()

    def reload(self) -> None:
        with open(self.path) as f:
            self._data = yaml.safe_load(f) or {}
        self._mtime = os.path.getmtime(self.path)

    def _maybe_reload(self) -> None:
        """Pick up edits to the YAML without a restart."""
        try:
            mtime = os.path.getmtime(self.path)
        except OSError:
            return
        if mtime != self._mtime:
            self.reload()

    @property
    def version(self) -> int:
        return int(self._data.get("version", 0))

    @property
    def threshold(self) -> float:
        return float(self._data.get("confidence_threshold", 0.7))

    def effective_threshold(self, model_tau: float | None = None) -> float:
        """max(policy threshold, model tau) — contracts §7.5.

        The policy can only make routing stricter than the model's own tau, never
        looser: the bank's floor and the model's measured threshold both have to be
        met before a message is auto-routed.
        """
        if model_tau is None:
            return self.threshold
        return max(self.threshold, float(model_tau))

    def as_dict(self) -> dict:
        """The policy file as JSON, for GET /v1/policy. A copy, not the live dict."""
        self._maybe_reload()
        import copy

        return copy.deepcopy(self._data)

    def _route_cfg(self, route: str) -> dict:
        return self._data.get("routes", {}).get(route, {})

    def allows_cloud(self, route: str) -> bool:
        return bool(self._route_cfg(route).get("allow_cloud", False))

    def requires_masking(self, route: str) -> bool:
        return bool(self._route_cfg(route).get("require_masking", False))

    def decide(
        self, req: ChatRequest, prediction: dict, model_tau: float | None = None
    ) -> Decision:
        self._maybe_reload()
        version = self.version
        threshold = self.effective_threshold(model_tau)
        router_version = prediction.get("model_version", "unknown")

        # Hard rule 1: a photo always goes to the on-prem vision model.
        if req.has_image:
            return Decision(
                route="vision",
                confidence=1.0,
                reason="image_present",
                policy_version=version,
                router_version=router_version,
            )

        # Hard rule 2: not confident enough means a human takes it.
        confidence = float(prediction["confidence"])
        if confidence < threshold:
            return Decision(
                route="handoff",
                confidence=confidence,
                reason=f"low_confidence<{threshold:.2f}",
                policy_version=version,
                router_version=router_version,
            )

        # Otherwise follow the router's best route.
        route = prediction["route"]
        return Decision(
            route=route,
            confidence=confidence,
            reason=f"model:{route}",
            policy_version=version,
            router_version=router_version,
        )
