"""OCR fallback for the vision route (used when the vision model is down or its
output fails validation).

Uses RapidOCR: PaddleOCR's PP-OCRv4 models converted to ONNX. The models ship inside
the pip wheel, so nothing is downloaded at runtime - required on the no-internet
network. Plain PaddleOCR (paddlepaddle) downloads its models on first use and adds
~1 GB to the image, so we do not use it directly.

Optional dependency: if rapidocr_onnxruntime is not installed, ``available()`` is
False and the vision backend skips the fallback.
"""

from __future__ import annotations

import io
import re
from functools import lru_cache
from typing import Any

CNIC = re.compile(r"\b(\d{5})\s*-?\s*(\d{7})\s*-?\s*(\d)\b")
AMOUNT = re.compile(r"(?:PKR|Rs\.?)\s*([\d,]+(?:\.\d{1,2})?)", re.I)
DATE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{4}|\d{1,2}[- ][A-Za-z]{3}[- ]\d{4})\b"
)

LABELS = {
    "name": ("consumer name", "customer name", "name"),
    "address": ("address",),
    "city": ("city",),
    "due_date": ("due date",),
    "bill_amount": ("amount payable within due date", "amount payable", "amount due", "total"),
    "cnic": ("identity number", "cnic"),
}


def available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def _engine() -> Any:
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def read_lines(image: bytes) -> list[str]:
    """OCR the image; return text lines top to bottom."""
    from PIL import Image

    img = Image.open(io.BytesIO(image)).convert("RGB")
    result, _ = _engine()(img)
    if not result:
        return []
    # each item: [box(4 points), text, score]; sort by the box's top y, then x
    items = sorted(result, key=lambda r: (round(r[0][0][1] / 12), r[0][0][0]))
    return [str(r[1]).strip() for r in items if float(r[2]) > 0.5]


def _norm(s: str) -> str:
    # PP-OCR's recogniser often drops spaces ("ConsumerName"), so compare without them.
    return re.sub(r"[^a-z]", "", s.lower())


def respace(s: str) -> str:
    """Put back the spaces OCR dropped: 'House21,Street3' -> 'House 21, Street 3'."""
    s = re.sub(r",\s*", ", ", s)
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Za-z])(\d)", r"\1 \2", s)
    return re.sub(r"\s+", " ", s).strip()


def parse(lines: list[str]) -> dict[str, Any]:
    """Pull the fields out of OCR lines: 'Label' followed by its value line."""
    out: dict[str, Any] = dict.fromkeys(LABELS)
    for i, line in enumerate(lines[:-1]):
        key = _norm(line)
        for field, labels in LABELS.items():
            if out[field] is None and key in {_norm(label) for label in labels}:
                value = lines[i + 1].strip()
                out[field] = respace(value) if field in ("name", "address", "city") else value
    text = "\n".join(lines)
    if m := CNIC.search(text):
        out["cnic"] = "-".join(m.groups())
    elif out["cnic"]:
        out["cnic"] = None
    if out["bill_amount"]:
        m = AMOUNT.search(out["bill_amount"]) or re.search(r"([\d,]+)", out["bill_amount"])
        out["bill_amount"] = float(m.group(1).replace(",", "")) if m else None
    if out["due_date"]:
        m = DATE.search(out["due_date"])
        out["due_date"] = m.group(1) if m else None
    low = text.lower()
    if "bill" in low or out["bill_amount"]:
        out["doc_type"] = "utility_bill"
    elif out["cnic"]:
        out["doc_type"] = "cnic"
    else:
        out["doc_type"] = "other"
    return out
