"""Speed and quality of the on-prem models on THIS machine (project plan task:
"test reply quality and speed on our hardware").

    OLLAMA_URL=http://localhost:11434 python backends/eval/bench_ollama.py

Measures, per model: cold load time, latency p50/p95, output tokens/s, and quality:
  - SLM (qwen2.5:3b): intent accuracy on 20 labelled account messages
  - vision (qwen2.5vl:3b): field accuracy on 6 of the synthetic images
  - embeddings (nomic-embed-text): time per query
Writes backends/eval/bench-<hostname>.md; paste it into the PR / report.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import platform
import socket
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backends.config import Settings  # noqa: E402
from backends.eval.eval_vision import score  # noqa: E402
from backends.ollama import OllamaClient  # noqa: E402
from backends.slm import SLMBackend  # noqa: E402
from backends.vision import VisionBackend  # noqa: E402

SLM_CASES = [
    ("Please block my debit card", "block_card"),
    ("I lost my card ending 7046, block it now", "block_card"),
    ("my wallet got stolen with my mastercard", "block_card"),
    ("can you freeze my card for a while", "block_card"),
    ("I found my card, please turn it back on", "unblock_card"),
    ("unblock card 3435", "unblock_card"),
    ("what's my balance", "balance"),
    ("how much money is in my savings account?", "balance"),
    ("balance check for account ending 5678", "balance"),
    ("did my transfer to Hira go through?", "transfer_status"),
    ("status of TRF261210000129", "transfer_status"),
    ("I sent 50k yesterday, where is it", "transfer_status"),
    ("show me my last 5 transactions", "recent_transactions"),
    ("what did I spend on this week", "recent_transactions"),
    ("mini statement please", "recent_transactions"),
    ("is my card still active?", "card_status"),
    ("when does my debit card expire", "card_status"),
    ("send 5000 to Bilal Ahmed PK14RAHB0000020011223344", "transfer_money"),
    ("I want to transfer money to my brother", "transfer_money"),
    ("what's the weather today", "unknown"),
]
VISION_FILES = ["id_01.jpg", "id_05.jpg", "id_09.jpg", "bill_01.jpg", "bill_04.jpg", "bill_08.jpg"]
VISION_DIR = Path(__file__).parent / "vision"


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


async def unload(s: Settings) -> None:
    """Free RAM so the next model's load time is a cold start (keep_alive 0)."""
    async with httpx.AsyncClient(base_url=s.ollama_url, timeout=60, trust_env=False) as c:
        for m in (s.slm_model, s.vision_model, s.embed_model):
            with contextlib.suppress(httpx.HTTPError):
                await c.post("/api/generate", json={"model": m, "keep_alive": 0})


async def bench_slm(s: Settings) -> dict:
    slm = SLMBackend(s)
    await unload(s)
    t = time.perf_counter()
    await slm.ollama.chat(s.slm_model, [{"role": "user", "content": "hi"}], num_predict=1)
    cold = time.perf_counter() - t
    lat, tps, right, wrong = [], [], 0, []
    for msg, gold in SLM_CASES:
        t = time.perf_counter()
        fields, _, t_out, _, source = await slm.extract(msg)
        dt = time.perf_counter() - t
        if source != "model":
            raise SystemExit(f"SLM model call failed for {msg!r}: is {s.slm_model} pulled?")
        lat.append(dt)
        tps.append(t_out / dt if dt else 0)
        if fields["intent"] == gold:
            right += 1
        else:
            wrong.append(f"{msg!r}: got {fields['intent']}, want {gold}")
    return {
        "model": s.slm_model,
        "cold_load_s": round(cold, 1),
        "p50_s": round(statistics.median(lat), 2),
        "p95_s": round(pct(lat, 0.95), 2),
        "tokens_per_s": round(statistics.mean(tps), 1),
        "intent_accuracy": f"{right}/{len(SLM_CASES)}",
        "errors": wrong,
    }


async def bench_vision(s: Settings) -> dict:
    v = VisionBackend(s, use_ocr=False)
    labels = {
        r["file"]: r
        for r in map(json.loads, (VISION_DIR / "labels.jsonl").read_text().splitlines())
    }
    await unload(s)
    lat, correct, total, first = [], 0, 0, None
    for f in VISION_FILES:
        t = time.perf_counter()
        try:
            pred, *_ = await v.extract((VISION_DIR / f).read_bytes())
        except Exception as e:  # noqa: BLE001 - report and continue
            pred = {}
            print(f"vision failed on {f}: {e}")
        dt = time.perf_counter() - t
        first = first if first is not None else dt
        lat.append(dt)
        sc = score(pred, labels[f])
        correct += sum(sc.values())
        total += len(sc)
    warm = lat[1:] or lat
    return {
        "model": s.vision_model,
        "first_call_incl_load_s": round(first, 1),
        "p50_s": round(statistics.median(warm), 2),
        "p95_s": round(pct(warm, 0.95), 2),
        "field_accuracy": f"{correct}/{total}",
    }


async def bench_embed(s: Settings) -> dict:
    o = OllamaClient(s.ollama_url, s.ollama_timeout)
    await unload(s)
    t = time.perf_counter()
    await o.embed(s.embed_model, ["warm up"])
    cold = time.perf_counter() - t
    lat = []
    for q in [m for m, _ in SLM_CASES[:10]]:
        t = time.perf_counter()
        await o.embed(s.embed_model, [q])
        lat.append(time.perf_counter() - t)
    return {
        "model": s.embed_model,
        "cold_load_s": round(cold, 1),
        "p50_s": round(statistics.median(lat), 3),
    }


async def main_async(args: argparse.Namespace) -> str:
    s = Settings()
    out = [
        f"# Ollama benchmark on {socket.gethostname()}",
        "",
        f"- Machine: {platform.platform()}, {platform.processor() or platform.machine()}",
        f"- Ollama: {s.ollama_url}",
        f"- Date: {time.strftime('%Y-%m-%d %H:%M')}",
        "",
    ]
    for name, fn in (("SLM", bench_slm), ("Vision", bench_vision), ("Embeddings", bench_embed)):
        if name.lower() in args.skip:
            continue
        print(f"running {name}...")
        r = await fn(s)
        errors = r.pop("errors", [])
        out += [f"## {name}", "", "| metric | value |", "|---|---|"]
        out += [f"| {k} | {v} |" for k, v in r.items()]
        if errors:
            out += ["", "Misclassified:", *[f"- {e}" for e in errors]]
        out.append("")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip", nargs="*", default=[], help="slm vision embeddings")
    args = p.parse_args()
    report = asyncio.run(main_async(args))
    path = Path(__file__).parent / f"bench-{socket.gethostname()}.md"
    path.write_text(report)
    print(report)
    print(f"\nwritten to {path}")


if __name__ == "__main__":
    main()
