"""Load rag/docs/*.md into ChromaDB with on-prem Ollama embeddings.

    python -m backends.rag_ingest --docs rag/docs --reset

Reads OLLAMA_URL, CHROMA_URL, EMBED_MODEL, RAG_COLLECTION (backends/config.py).
Locally with `make dev`: OLLAMA_URL=http://localhost:11434 CHROMA_URL=http://localhost:8001
"""

from __future__ import annotations

import argparse
import asyncio

from .config import Settings
from .rag import ingest, load_docs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--docs", default="rag/docs")
    p.add_argument("--reset", action="store_true", help="drop the collection first")
    p.add_argument("--dry-run", action="store_true", help="only show the chunks")
    args = p.parse_args()
    if args.dry_run:
        for c in load_docs(args.docs):
            m = c["metadata"]
            print(f"{c['id']}  {m['source']:<38} {m['section'][:40]:<40} {len(c['text'])} chars")
        return
    s = Settings()
    n = asyncio.run(ingest(args.docs, s, reset=args.reset))
    print(f"Ingested {n} chunks into {s.chroma_url} collection {s.rag_collection!r}")


if __name__ == "__main__":
    main()
