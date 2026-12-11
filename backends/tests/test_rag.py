from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest
from conftest import fake_ollama

from backends.base import BackendRequest
from backends.chroma import ChromaClient
from backends.config import Settings
from backends.eval.hash_embed import hash_embed
from backends.rag import NO_ANSWER, RAGBackend, chunk_markdown, ingest, load_docs

pytestmark = pytest.mark.anyio  # async tests run on asyncio (anyio comes with httpx)

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "rag" / "docs"


def test_chunks_have_title_section_and_source():
    chunks = load_docs(DOCS)
    assert len(chunks) > 30
    sections = {(c["metadata"]["doc_id"], c["metadata"]["section"]) for c in chunks}
    assert ("schedule-of-charges", "Debit cards") in sections
    c = next(c for c in chunks if c["metadata"]["section"] == "Debit cards")
    assert c["text"].startswith("Rahbar Bank Schedule of Charges - Debit cards")
    assert "PKR 2,500" in c["text"]
    assert len({c["id"] for c in chunks}) == len(chunks)  # stable, unique ids


def test_long_section_is_split():
    body = "---\ntitle: T\n---\n## Big\n\n" + "\n\n".join("word " * 60 for _ in range(10))
    parts = chunk_markdown(body, "t.md")
    assert len(parts) > 1
    assert all(p["metadata"]["section"] == "Big" for p in parts)


def test_every_eval_pair_points_at_a_real_section():
    sections = {(c["metadata"]["doc_id"], c["metadata"]["section"]) for c in load_docs(DOCS)}
    pairs = [json.loads(x) for x in (ROOT / "rag/eval/qa.jsonl").read_text().splitlines()]
    assert len(pairs) == 30
    for p in pairs:
        assert (p["doc_id"], p["section"]) in sections, p


class FakeChroma(ChromaClient):
    def __init__(self, hits):
        super().__init__("http://chroma")
        self.hits = hits

    async def query(self, name, embedding, k):
        return self.hits[:k]


HIT = {
    "id": "x",
    "document": "Rahbar Bank Schedule of Charges - Debit cards\n\nClassic annual fee: PKR 2,500",
    "metadata": {"source": "schedule-of-charges.md", "section": "Debit cards", "title": "SoC"},
    "distance": 0.21,
}


async def test_answer_has_citations_for_cited_sources():
    ollama = fake_ollama(
        chat=lambda body: "The Classic card's annual fee is PKR 2,500 [1].",
        embed=lambda texts: [[0.1] * 4 for _ in texts],
    )
    far = dict(HIT, id="y", distance=0.5, metadata=dict(HIT["metadata"], section="ATM charges"))
    rag = RAGBackend(Settings(), ollama=ollama, chroma=FakeChroma([HIT, far]))
    resp = await rag.generate(BackendRequest(message="annual fee on classic card?"))
    assert "PKR 2,500" in resp.text
    assert [c["section"] for c in resp.citations] == ["Debit cards"]  # only [1] was cited
    assert resp.citations[0]["source"] == "schedule-of-charges.md"


async def test_nothing_relevant_means_no_model_call():
    calls = []
    ollama = fake_ollama(
        chat=lambda body: calls.append(body) or "made up",
        embed=lambda texts: [[0.1] * 4 for _ in texts],
    )
    rag = RAGBackend(Settings(), ollama=ollama, chroma=FakeChroma([dict(HIT, distance=0.95)]))
    resp = await rag.generate(BackendRequest(message="who won the cricket match?"))
    assert resp.text == NO_ANSWER
    assert not calls


@pytest.mark.skipif(not os.getenv("CHROMA_URL"), reason="set CHROMA_URL to a ChromaDB server")
async def test_ingest_and_query_real_chroma(monkeypatch):
    monkeypatch.setenv("RAG_COLLECTION", "test_rahbar_docs")
    s = Settings()
    ollama = fake_ollama(embed=lambda texts: [hash_embed(t) for t in texts])
    chroma = ChromaClient(s.chroma_url)
    n = await ingest(DOCS, s, ollama=ollama, chroma=chroma, reset=True)
    assert n == len(load_docs(DOCS))
    [vec] = await ollama.embed(s.embed_model, ["annual fee classic debit card"])
    hits = await chroma.query(s.rag_collection, vec, 3)
    assert hits[0]["metadata"]["doc_id"] == "schedule-of-charges"
    await chroma.delete_collection(s.rag_collection)


async def test_ollama_embed_count_mismatch_is_an_error():
    from backends.base import BackendError

    ollama = fake_ollama(embed=lambda texts: [])
    with pytest.raises(BackendError):
        await ollama.embed("m", ["a", "b"])


def test_chroma_client_does_not_use_proxy():
    # Internal services must never be reached through HTTPS_PROXY.
    assert ChromaClient("http://chromadb:8000")._client()._trust_env is False
    assert isinstance(ChromaClient("http://c")._client(), httpx.AsyncClient)
