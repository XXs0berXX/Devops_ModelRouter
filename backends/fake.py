"""FakeBackend: canned replies, no model calls. The stub from the project plan
("SLM, vision, RAG, LLM -> FakeBackend returning canned replies").

Used by the gateway and frontend before the models run, and by CI, where there is
no Ollama and no cloud key. Turn it on for every route with BACKENDS_FAKE=1.
"""

from __future__ import annotations

from .base import BackendRequest, BackendResponse

CANNED = {
    "slm": "Your current account ending 5678 has a balance of PKR 225,000.50. (fake SLM)",
    "rag": (
        "The annual fee for the Rahbar Classic debit card is PKR 2,500 plus FED. (fake RAG) [1]"
    ),
    "vision": "I read your document: name Ayesha Khan, CNIC 42101-1234567-2. (fake vision)",
    "llm": (
        "I'm sorry the ATM did not dispense your cash. I've logged a complaint and the "
        "amount is usually reversed within 10 working days. (fake LLM)"
    ),
}


class FakeBackend:
    def __init__(self, name: str) -> None:
        if name not in CANNED:
            raise ValueError(f"unknown backend {name!r}")
        self.name = name

    async def generate(self, request: BackendRequest) -> BackendResponse:
        citations = []
        if self.name == "rag":
            citations = [
                {
                    "id": 1,
                    "source": "schedule-of-charges.md",
                    "section": "Debit cards",
                    "snippet": "Rahbar Classic (PayPak) annual fee: PKR 2,500",
                }
            ]
        data = {}
        if self.name == "vision":
            data = {"doc_type": "cnic", "name": "Ayesha Khan", "cnic": "42101-1234567-2"}
        return BackendResponse(
            text=CANNED[self.name],
            citations=citations,
            tokens_in=len(request.message.split()),
            tokens_out=len(CANNED[self.name].split()),
            model=f"fake-{self.name}",
            data=data,
            reason="fake_backend",
        )
