"""RAG eval on the 30 question-answer pairs in rag/eval/qa.jsonl.

    # retrieval only (needs Ollama embeddings + ChromaDB, docs ingested)
    python backends/eval/eval_rag.py
    # plus generated answers: keyword accuracy and whether the gold section is cited
    python backends/eval/eval_rag.py --answers
    # offline pipeline check: hashed bag-of-words instead of Ollama (NOT a real score)
    python backends/eval/eval_rag.py --embedder hash --ingest

Retrieval hit rate@k: the gold (doc, section) is among the top-k chunks. MRR is the
mean of 1/rank of the gold chunk. Answer accuracy: every expected keyword appears
("a|b" accepts either wording).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backends.base import BackendRequest  # noqa: E402
from backends.config import Settings  # noqa: E402
from backends.rag import RAGBackend, ingest  # noqa: E402

QA = ROOT / "rag" / "eval" / "qa.jsonl"


async def run(args: argparse.Namespace) -> dict:
    s = Settings()
    ollama = None
    if args.embedder == "hash":
        from backends.eval.hash_embed import HashEmbedOllama

        ollama = HashEmbedOllama(s.ollama_url)
    backend = RAGBackend(s, ollama=ollama)
    if args.ingest:
        n = await ingest(
            ROOT / "rag" / "docs", s, ollama=backend.ollama, chroma=backend.chroma, reset=True
        )
        print(f"ingested {n} chunks")

    pairs = [json.loads(line) for line in QA.read_text().splitlines() if line.strip()]
    rows = []
    for qa in pairs:
        hits = await backend.chroma.query(
            s.rag_collection,
            (await backend.ollama.embed(s.embed_model, [_q(s, qa["question"])]))[0],
            args.k,
        )
        keys = [(h["metadata"].get("doc_id"), h["metadata"].get("section")) for h in hits]
        gold = (qa["doc_id"], qa["section"])
        rank = keys.index(gold) + 1 if gold in keys else None
        row = {
            "question": qa["question"],
            "rank": rank,
            "top": keys[0] if keys else None,
            "top_distance": round(hits[0]["distance"], 3) if hits else None,
        }
        if args.answers:
            t = time.perf_counter()
            resp = await backend.generate(BackendRequest(message=qa["question"]))
            row["secs"] = round(time.perf_counter() - t, 2)
            row["answer"] = resp.text
            text = resp.text.lower()
            # each expected item must appear; "a|b" accepts either wording
            row["answer_ok"] = all(
                any(alt.strip().lower() in text for alt in k.split("|"))
                for k in qa["answer_contains"]
            )
            row["cites_gold"] = any(c.get("section") == qa["section"] for c in resp.citations)
        rows.append(row)
        flag = f"rank {rank}" if rank else "MISS"
        extra = f"  answer {'ok' if row.get('answer_ok') else 'WRONG'}" if args.answers else ""
        print(f"{flag:<7} {qa['question'][:70]}{extra}")

    n = len(rows)
    report = {
        "embedder": args.embedder if args.embedder == "hash" else s.embed_model,
        "k": args.k,
        "hit_rate_at_1": round(sum(r["rank"] == 1 for r in rows) / n, 4),
        f"hit_rate_at_{args.k}": round(sum(r["rank"] is not None for r in rows) / n, 4),
        "mrr": round(sum(1 / r["rank"] for r in rows if r["rank"]) / n, 4),
    }
    if args.answers:
        report["answer_accuracy"] = round(sum(r["answer_ok"] for r in rows) / n, 4)
        report["cites_gold_section"] = round(sum(r["cites_gold"] for r in rows) / n, 4)
        report["mean_secs"] = round(sum(r["secs"] for r in rows) / n, 2)
    print(json.dumps(report, indent=2))
    report["rows"] = rows
    return report


def _q(s: Settings, question: str) -> str:
    from backends.rag import _embed_prefix

    return _embed_prefix(s.embed_model, "query") + question


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--answers", action="store_true", help="also generate and score answers")
    p.add_argument("--embedder", choices=["ollama", "hash"], default="ollama")
    p.add_argument("--ingest", action="store_true", help="(re)ingest rag/docs first")
    p.add_argument("--out", default=None, help="write the JSON report here")
    args = p.parse_args()
    report = asyncio.run(run(args))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
