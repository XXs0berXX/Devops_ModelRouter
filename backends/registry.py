"""get_backend(route) for the gateway."""

from __future__ import annotations

import os

from .base import Backend
from .config import Settings
from .fake import FakeBackend

ROUTES = ("slm", "vision", "rag", "llm")


def get_backend(name: str, settings: Settings | None = None) -> Backend:
    """Real backend for a route, or FakeBackend when BACKENDS_FAKE=1.

    BACKENDS_FAKE can also list routes, e.g. BACKENDS_FAKE=vision,llm, to fake only
    those (handy on a laptop without the vision model or a cloud key).
    """
    if name not in ROUTES:
        raise ValueError(f"no backend for route {name!r} (handoff calls no model)")
    fake = os.getenv("BACKENDS_FAKE", "").strip().lower()
    if fake in ("1", "true", "all") or name in {x.strip() for x in fake.split(",")}:
        return FakeBackend(name)
    s = settings or Settings()
    if name == "slm":
        from .slm import SLMBackend

        return SLMBackend(s)
    if name == "rag":
        from .rag import RAGBackend

        return RAGBackend(s)
    if name == "vision":
        from .vision import VisionBackend

        return VisionBackend(s)
    from .llm import LLMBackend

    return LLMBackend(s)
