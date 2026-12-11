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

# Generous because Ollama loads one model at a time: a text->photo switch
# costs a model load of several seconds on the VM. Vision on the CPU-only VM takes
# about 60-70 s per photo (model load + ~29 s image decode + generation), so it gets
# 150 s by default; override with VISION_TIMEOUT_SECONDS.
TIMEOUTS = {
    "slm": 30,
    "rag": 30,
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
