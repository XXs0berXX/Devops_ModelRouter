"""Vision eval: field accuracy on the 20 synthetic CNIC and bill images.

    python backends/eval/eval_vision.py              # vision model (needs Ollama), OCR fallback
    python backends/eval/eval_vision.py --ocr-only   # only the RapidOCR fallback, no Ollama

Fields scored: name, cnic, address, city (all docs), bill_amount, due_date (bills).
Strings compare case- and whitespace-insensitively. Writes a JSON report next to
the images unless --no-write.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backends import ocr  # noqa: E402
from backends.base import BackendError  # noqa: E402
from backends.config import Settings  # noqa: E402
from backends.vision import VisionBackend, normalize  # noqa: E402

DIR = Path(__file__).parent / "vision"


def _canon(v: object) -> object:
    if isinstance(v, str):
        return re.sub(r"[^a-z0-9]", "", v.lower())
    return v


def score(pred: dict, gold: dict) -> dict[str, bool]:
    fields = ["name", "address", "city"]
    fields += ["cnic"] if gold["doc_type"] == "cnic" else ["bill_amount", "due_date"]
    gold_addr = gold["address"]
    if gold.get("city") and gold_addr.endswith(", " + gold["city"]):
        gold_addr = gold_addr[: -len(gold["city"]) - 2]
    g = dict(gold, address=gold_addr)
    return {f: _canon(pred.get(f)) == _canon(g.get(f)) for f in fields}


async def run(ocr_only: bool) -> dict:
    labels = [json.loads(line) for line in (DIR / "labels.jsonl").read_text().splitlines()]
    backend = VisionBackend(Settings())
    rows, per_field = [], {}
    for gold in labels:
        image = (DIR / gold["file"]).read_bytes()
        t = time.perf_counter()
        if ocr_only:
            pred, source = (
                normalize(ocr.parse(await asyncio.to_thread(ocr.read_lines, image))),
                "rapidocr",
            )
        else:
            try:
                pred, source, _, _ = await backend.extract(image)
            except BackendError as e:
                pred, source = {}, "error"
                print(f"{gold['file']}: {e}")
        secs = time.perf_counter() - t
        s = score(pred, gold)
        for f, ok in s.items():
            per_field.setdefault(f, []).append(ok)
        rows.append(
            {
                "file": gold["file"],
                "source": source,
                "secs": round(secs, 2),
                "correct": s,
                "pred": pred,
            }
        )
        mark = "".join("✓" if ok else "✗" for ok in s.values())
        print(
            f"{gold['file']:<12} {source:<14} {secs:5.1f}s  {mark}  "
            + ", ".join(f for f, ok in s.items() if not ok)
        )
    total = [ok for oks in per_field.values() for ok in oks]
    report = {
        "mode": "ocr-only" if ocr_only else "model+fallback",
        "field_accuracy": round(sum(total) / len(total), 4),
        "per_field": {f: round(sum(v) / len(v), 4) for f, v in per_field.items()},
        "docs_all_fields_correct": sum(all(r["correct"].values()) for r in rows),
        "n_docs": len(rows),
        "mean_secs": round(sum(r["secs"] for r in rows) / len(rows), 2),
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ocr-only", action="store_true")
    p.add_argument("--no-write", action="store_true")
    args = p.parse_args()
    report = asyncio.run(run(args.ocr_only))
    if not args.no_write:
        name = "report-ocr.json" if args.ocr_only else "report-model.json"
        (DIR.parent / name).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
