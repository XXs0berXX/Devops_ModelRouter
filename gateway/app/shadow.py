"""Shadow mode (docs/contracts.md §7.3): the @challenger model's opinion, never acted on.

When `retrain.py` registers a model that passed the quality gate, it gets the MLflow
alias `@challenger`. For every text message the gateway answers, this module also asks
the challenger, and writes one `shadow_predictions` row. `promote.py` later joins those
rows with `audit_log` (production's route) and `feedback` (the agent's label) and moves
`@production` only if the challenger did at least as well on real traffic.

What the row holds. `audit_log.route` is production's *decided* route: below the
threshold it is `handoff`, not the model's top route. So the challenger goes through
the same policy, with its own τ, and the row holds the route it would have decided.
Storing its raw top route instead would tilt the comparison towards the challenger
whenever production was unsure.

Rules this module keeps:

- **Never on the request path.** The work runs in a background task after the reply
  is built; a slow or broken challenger cannot delay or fail a customer's message.
- **Never acted on, never shown, never sent anywhere.** Only the route and the version
  are stored, in the bank's own Postgres.
- **Off unless there is something to compare.** No row when: the router is the stub
  or a local folder (no registry), no `@challenger` alias exists, the challenger is
  the production version (after a promotion the alias still points there), the
  message has a photo (vision is a hard rule, not a model decision), or there is no
  database to write to.
- **Picks up a new challenger without a restart.** The alias is re-checked at most
  every `ROUTER_RELOAD_SECONDS` (default 300, §7.4), in the background task.

`SHADOW_MODE=0` turns it off.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time

from app import audit

log = logging.getLogger(__name__)

CHALLENGER_ALIAS = "challenger"


def challenger_uri(production_uri: str | None) -> str | None:
    """`models:/name@production` -> `models:/name@challenger`; None if not a registry alias.

    `ROUTER_CHALLENGER_URI` overrides it.
    """
    explicit = os.getenv("ROUTER_CHALLENGER_URI")
    if explicit:
        return explicit
    if not production_uri or not production_uri.startswith("models:/"):
        return None
    name, sep, _alias = production_uri[len("models:/") :].partition("@")
    if not sep or not name:
        return None
    return f"models:/{name}@{CHALLENGER_ALIAS}"


def _alias_version(uri: str) -> str | None:
    """Which version the alias points to now ('modelroute-router:v2'), or None."""
    from mlflow import MlflowClient

    name, _, alias = uri[len("models:/") :].partition("@")
    try:
        mv = MlflowClient().get_model_version_by_alias(name, alias)
    except Exception:  # noqa: BLE001 - alias missing or registry down: no challenger
        return None
    return f"{name}:v{mv.version}"


def _load_model(uri: str):
    from router import RouterModel

    return RouterModel.load(uri)


class Shadow:
    """Holds the challenger and refreshes it from the registry now and then."""

    def __init__(
        self,
        uri: str | None,
        reload_seconds: float = 300.0,
        alias_version=_alias_version,
        load_model=_load_model,
        clock=time.monotonic,
    ) -> None:
        self.uri = uri
        self.reload_seconds = reload_seconds
        self._alias_version = alias_version
        self._load_model = load_model
        self._clock = clock
        self._model = None
        self._checked_at: float | None = None
        self._lock = threading.Lock()

    @property
    def model(self):
        return self._model

    def refresh(self, force: bool = False) -> None:
        """Reload the challenger if its alias moved, drop it if the alias is gone.

        Blocking (it may call MLflow): run it in a thread, never on the event loop.
        """
        if self.uri is None:
            return
        now = self._clock()
        with self._lock:
            if (
                not force
                and self._checked_at is not None
                and now - self._checked_at < self.reload_seconds
            ):
                return
            self._checked_at = now
        if not self.uri.startswith("models:/"):  # a fixed URI: load once
            if self._model is None:
                self._try_load()
            return
        version = self._alias_version(self.uri)
        if version is None:
            if self._model is not None:
                log.info("shadow: no @%s alias any more; shadow mode idle", CHALLENGER_ALIAS)
            self._model = None
            return
        if self._model is None or self._model.version != version:
            self._try_load()

    def _try_load(self) -> None:
        try:
            model = self._load_model(self.uri)
        except Exception as exc:  # noqa: BLE001 - a broken challenger only stops shadow mode
            log.warning("shadow: challenger %s could not be loaded (%s)", self.uri, exc)
            self._model = None
            return
        log.info("shadow: challenger %s loaded", model.version)
        self._model = model

    def entry(self, req, message_id: str, policy, production_version: str | None):
        """The shadow_predictions row for one message, or None if there is none to write.

        Blocking (refresh may call MLflow, predict runs the model): call it in a thread.
        """
        if req.has_image:
            return None
        self.refresh()
        model = self._model
        if model is None or model.version == production_version:
            return None
        prediction = model.predict(req.message).to_dict()
        decision = policy.decide(req, prediction, model_tau=model.tau)
        return audit.ShadowEntry(
            message_id=message_id,
            challenger_route=decision.route,
            challenger_version=model.version,
        )


def _build() -> Shadow | None:
    if os.getenv("SHADOW_MODE", "1") == "0" or os.getenv("ROUTER_STUB") == "1":
        return None
    uri = challenger_uri(os.getenv("ROUTER_MODEL_URI"))
    if uri is None:
        return None
    return Shadow(uri, reload_seconds=float(os.getenv("ROUTER_RELOAD_SECONDS", "300")))


shadow = _build()
_tasks: set[asyncio.Task] = set()  # keep a reference so a running task is not collected


async def _run(req, message_id: str, policy, production_version: str | None) -> None:
    try:
        row = await asyncio.to_thread(shadow.entry, req, message_id, policy, production_version)
        if row is not None:
            await audit.record(row)
    except Exception as exc:  # noqa: BLE001 - shadow mode must never surface an error
        log.warning("shadow prediction dropped: %s", exc)


def schedule(req, message_id: str, policy, production_version: str | None) -> None:
    """Start the challenger's prediction for this message in the background."""
    if shadow is None or not audit.store.enabled or req.has_image:
        return
    task = asyncio.create_task(_run(req, message_id, policy, production_version))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
