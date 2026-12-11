"""Tiny ChromaDB REST client (server chromadb/chroma:0.5.23, API v1).

We send our own embeddings (Ollama, on-prem) instead of Chroma's default embedding
function, which downloads an ONNX model at first use - impossible on the internal
network. Plain HTTP also keeps the gateway image free of the chromadb package.
"""

from __future__ import annotations

from typing import Any

import httpx

from .base import BackendError


class ChromaClient:
    def __init__(self, base_url: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._base = base_url.rstrip("/") + "/api/v1"
        self._transport = transport
        self._ids: dict[str, str] = {}

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base, timeout=10.0, transport=self._transport, trust_env=False
        )

    async def _post(self, path: str, body: dict[str, Any]) -> Any:
        try:
            async with self._client() as c:
                r = await c.post(path, json=body)
                r.raise_for_status()
                return r.json()
        except httpx.HTTPError as e:
            raise BackendError(f"chroma {path} failed: {e}") from e

    async def collection_id(self, name: str, create: bool = False) -> str:
        if name in self._ids:
            return self._ids[name]
        if create:
            data = await self._post(
                "/collections",
                {"name": name, "metadata": {"hnsw:space": "cosine"}, "get_or_create": True},
            )
        else:
            try:
                async with self._client() as c:
                    r = await c.get(f"/collections/{name}")
                    r.raise_for_status()
                    data = r.json()
            except httpx.HTTPError as e:
                raise BackendError(
                    f"chroma collection {name!r} missing - run `make rag-ingest`: {e}"
                ) from e
        self._ids[name] = data["id"]
        return data["id"]

    async def delete_collection(self, name: str) -> None:
        self._ids.pop(name, None)
        async with self._client() as c:
            r = await c.delete(f"/collections/{name}")
            # Chroma 0.5 answers 400 "does not exist" for a missing collection.
            if r.status_code >= 400 and "does not exist" not in r.text:
                raise BackendError(f"chroma delete {name!r} failed: {r.status_code} {r.text}")

    async def upsert(
        self,
        name: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        cid = await self.collection_id(name, create=True)
        await self._post(
            f"/collections/{cid}/upsert",
            {"ids": ids, "embeddings": embeddings, "documents": documents, "metadatas": metadatas},
        )

    async def query(self, name: str, embedding: list[float], k: int) -> list[dict[str, Any]]:
        cid = await self.collection_id(name)
        data = await self._post(
            f"/collections/{cid}/query",
            {
                "query_embeddings": [embedding],
                "n_results": k,
                "include": ["documents", "metadatas", "distances"],
            },
        )
        return [
            {"id": i, "document": d, "metadata": m or {}, "distance": dist}
            for i, d, m, dist in zip(
                data["ids"][0],
                data["documents"][0],
                data["metadatas"][0],
                data["distances"][0],
                strict=True,
            )
        ]
