"""One backend per route, with a fallback when a backend fails.

The gateway never talks to Ollama, Chroma or Groq itself: it calls
``backends.get_backend(route)`` (docs/contracts.md §3) and lets Ali Hamza's
adapters do the work.
"""

from __future__ import annotations

import asyncio
import logging
import os

from backends import BackendError, BackendRequest, BackendResponse, get_backend

log = logging.getLogger(__name__)

ROUTES = ("slm", "rag", "vision", "llm")

# Where to go when a route fails. handoff means "give up, fetch a human".
FALLBACK = {"llm": "slm", "rag": "slm", "slm": "handoff", "vision": "handoff"}

# Generous because the CPU-only VM swaps models: after a photo, the vision model has
# pushed qwen2.5:3b out of memory, so the next SLM/RAG question needs a reload
# (~16 s) plus the answer (p95 ~20 s SLM, ~18 s mean RAG) and went past the old 30 s
# (measured: balance question -> handoff after 30.6 s). Vision takes ~115-145 s per
# photo on the VM (docs/benchmarks-vm.md). Override with *_TIMEOUT_SECONDS.
TIMEOUTS = {
    "slm": float(os.getenv("SLM_TIMEOUT_SECONDS", "90")),
    "rag": float(os.getenv("RAG_TIMEOUT_SECONDS", "90")),
    "vision": float(os.getenv("VISION_TIMEOUT_SECONDS", "150")),
    "llm": 30,
}

_backends: dict[str, object] = {}


def backend_for(route: str):
    """Build a backend the first time its route is used, then keep it.

    Lazy on purpose: the red-team job installs only gateway/requirements.txt, so a
    route whose adapter needs an extra package must not be constructed unless a
    request actually takes that route.
    """
    if route not in _backends:
        _backends[route] = get_backend(route)
    return _backends[route]


async def dispatch(
    route: str,
    message: str,
    *,
    customer_id: str | None = None,
    image: bytes | None = None,
    context: dict | None = None,
) -> tuple[BackendResponse | None, str]:
    """Try `route`, fall back on failure. Returns (BackendResponse|None, route_used)."""
    tried: set[str] = set()
    while route and route != "handoff" and route not in tried:
        tried.add(route)
        if route not in ROUTES:
            return None, "handoff"
        try:
            req = BackendRequest(
                message=message,
                customer_id=customer_id,
                image=image,
                context=context or {},
            )
            resp = await asyncio.wait_for(backend_for(route).generate(req), timeout=TIMEOUTS[route])
            return resp, route
        except (TimeoutError, BackendError) as exc:
            log.warning("backend %s failed (%s); falling back", route, exc)
            route = FALLBACK.get(route, "handoff")
        except Exception as exc:  # noqa: BLE001 - a broken adapter must not 500 the gateway
            log.exception("backend %s raised %s; falling back", route, type(exc).__name__)
            route = FALLBACK.get(route, "handoff")
    return None, "handoff"
