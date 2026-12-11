"""RAG route: product terms, schedule of charges, Islamic banking. On-prem by default.

query -> Ollama embedding -> ChromaDB top-k -> qwen2.5:3b answers only from the
retrieved sections, citing them as [1], [2]. If nothing relevant is retrieved the
backend says so instead of letting the model guess.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from .base import BackendRequest, BackendResponse
from .chroma import ChromaClient
from .config import Settings
from .ollama import OllamaClient

MAX_CHUNK_CHARS = 1200


# ---------------------------------------------------------------- chunking
def _front_matter(text: str) -> tuple[dict[str, str], str]:
    meta: dict[str, str] = {}
    if text.startswith("---\n"):
        head, _, body = text[4:].partition("\n---\n")
        for line in head.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                meta[key.strip()] = value.strip()
        return meta, body
    return meta, text


def chunk_markdown(text: str, source: str) -> list[dict[str, Any]]:
    """Split a markdown doc at ## headings; long sections split at paragraphs.

    Each chunk's text starts with "<doc title> - <section>" so the embedding knows
    the context (e.g. that a fee table is about debit cards).
    """
    meta, body = _front_matter(text)
    title = meta.get("title") or Path(source).stem
    doc_id = meta.get("doc_id") or Path(source).stem
    sections: list[tuple[str, str]] = []
    current, buf = "Overview", []
    for line in body.splitlines():
        if line.startswith("## "):
            if "".join(buf).strip():
                sections.append((current, "\n".join(buf).strip()))
            current, buf = line[3:].strip(), []
        elif line.startswith("# "):
            continue
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((current, "\n".join(buf).strip()))

    chunks = []
    for section, content in sections:
        parts, cur = [], ""
        for para in re.split(r"\n\s*\n", content):
            if cur and len(cur) + len(para) > MAX_CHUNK_CHARS:
                parts.append(cur)
                cur = para
            else:
                cur = f"{cur}\n\n{para}" if cur else para
        if cur:
            parts.append(cur)
        for i, part in enumerate(parts):
            body_text = f"{title} - {section}\n\n{part}"
            cid = hashlib.sha1(f"{doc_id}|{section}|{i}".encode(), usedforsecurity=False)
            chunks.append(
                {
                    "id": cid.hexdigest()[:16],
                    "text": body_text,
                    "metadata": {
                        "source": Path(source).name,
                        "doc_id": doc_id,
                        "title": title,
                        "section": section,
                        "part": i,
                    },
                }
            )
    return chunks


def load_docs(docs_dir: str | Path) -> list[dict[str, Any]]:
    chunks = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        chunks += chunk_markdown(path.read_text(encoding="utf-8"), str(path))
    return chunks


def _embed_prefix(model: str, kind: str) -> str:
    # nomic-embed-text is trained with these task prefixes; other models ignore them.
    if "nomic" in model:
        return "search_query: " if kind == "query" else "search_document: "
    return ""


async def ingest(
    docs_dir: str | Path,
    settings: Settings | None = None,
    ollama: OllamaClient | None = None,
    chroma: ChromaClient | None = None,
    reset: bool = False,
    batch: int = 16,
) -> int:
    s = settings or Settings()
    ollama = ollama or OllamaClient(s.ollama_url, s.ollama_timeout)
    chroma = chroma or ChromaClient(s.chroma_url)
    chunks = load_docs(docs_dir)
    if reset:
        await chroma.delete_collection(s.rag_collection)
    prefix = _embed_prefix(s.embed_model, "doc")
    for i in range(0, len(chunks), batch):
        part = chunks[i : i + batch]
        vectors = await ollama.embed(s.embed_model, [prefix + c["text"] for c in part])
        await chroma.upsert(
            s.rag_collection,
            ids=[c["id"] for c in part],
            embeddings=vectors,
            documents=[c["text"] for c in part],
            metadatas=[c["metadata"] for c in part],
        )
    return len(chunks)


# ---------------------------------------------------------------- answering
SYSTEM = """You are Rahbar Bank's assistant. Answer the customer's question using ONLY
the numbered sources below. Cite every fact with its source number in square brackets,
like [1] or [2]. Quote amounts, limits and timelines exactly as the sources give them.
When the sources give different values for different cases (for example a Rahbar ATM
and another bank's ATM, or a usual time and a maximum time), state each case. When they
give a default and a maximum someone can ask for, give the default first.
If the sources do not answer the question, say you don't have that information and
offer to connect the customer to an agent. Keep the answer under 100 words, in plain
English. Do not mention "sources" or "documents" by name; just cite the numbers.

Sources:
{sources}
"""

NO_ANSWER = (
    "I don't have that information in Rahbar Bank's product documents. "
    "Would you like me to connect you to one of our agents?"
)


class RAGBackend:
    name = "rag"

    def __init__(
        self,
        settings: Settings | None = None,
        ollama: OllamaClient | None = None,
        chroma: ChromaClient | None = None,
    ) -> None:
        self.s = settings or Settings()
        self.ollama = ollama or OllamaClient(self.s.ollama_url, self.s.ollama_timeout)
        self.chroma = chroma or ChromaClient(self.s.chroma_url)

    async def retrieve(self, question: str, k: int | None = None) -> list[dict[str, Any]]:
        prefix = _embed_prefix(self.s.embed_model, "query")
        [vector] = await self.ollama.embed(self.s.embed_model, [prefix + question])
        hits = await self.chroma.query(self.s.rag_collection, vector, k or self.s.rag_top_k)
        return [h for h in hits if h["distance"] <= self.s.rag_max_distance]

    async def generate(self, request: BackendRequest) -> BackendResponse:
        hits = await self.retrieve(request.message)
        if not hits:
            return BackendResponse(
                text=NO_ANSWER,
                model=self.s.slm_model,
                reason="rag: no relevant document",
            )
        sources = "\n\n".join(f"[{i}] {h['document']}" for i, h in enumerate(hits, 1))
        res = await self.ollama.chat(
            self.s.slm_model,
            [
                {"role": "system", "content": SYSTEM.format(sources=sources)},
                {"role": "user", "content": request.message},
            ],
            num_predict=220,
        )
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", res.content)}
        used = [i for i in range(1, len(hits) + 1) if i in cited] or [1]
        citations = [
            {
                "id": i,
                "source": hits[i - 1]["metadata"].get("source"),
                "title": hits[i - 1]["metadata"].get("title"),
                "section": hits[i - 1]["metadata"].get("section"),
                "snippet": _snippet(hits[i - 1]["document"]),
                "distance": round(hits[i - 1]["distance"], 4),
            }
            for i in used
        ]
        return BackendResponse(
            text=res.content.strip(),
            citations=citations,
            tokens_in=res.tokens_in,
            tokens_out=res.tokens_out,
            model=res.model,
            reason=f"rag: {len(hits)} chunks, top distance {hits[0]['distance']:.2f}",
        )


def _snippet(document: str, n: int = 220) -> str:
    body = document.split("\n\n", 1)[-1].replace("\n", " ")
    return body if len(body) <= n else body[: n - 1].rsplit(" ", 1)[0] + "…"
