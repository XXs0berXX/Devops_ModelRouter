"""ModelRoute model backends (Ali Hamza): slm, vision, rag, llm.

The gateway builds one backend per route and calls ``await backend.generate(req)``
(docs/contracts.md §3):

    from backends import BackendRequest, get_backend
    slm = get_backend("slm")
    resp = await slm.generate(BackendRequest(message="What's my balance?", customer_id="C0001"))
    resp.text, resp.citations, resp.tokens_in, resp.tokens_out, resp.model, resp.action

Set ``BACKENDS_FAKE=1`` to get FakeBackend (canned replies, no model calls) for every
route, the stub from the project plan.
"""

from .base import Backend, BackendError, BackendRequest, BackendResponse
from .fake import FakeBackend
from .registry import get_backend

__all__ = [
    "Backend",
    "BackendError",
    "BackendRequest",
    "BackendResponse",
    "FakeBackend",
    "get_backend",
]
