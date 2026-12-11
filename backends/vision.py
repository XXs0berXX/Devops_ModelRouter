"""Vision route: CNIC and utility-bill photos for KYC or address update. On-prem only;
the image goes to the internal Ollama server and nowhere else.

1. qwen2.5vl:3b extracts the fields as JSON (Ollama structured output).
2. Fields are validated (CNIC format, amount, date). If the model is down or the
   output fails validation, the RapidOCR fallback (PaddleOCR models) reads the image.
3. If the customer is logged in, the name and CNIC are checked against the bank's
   record. If they asked to update their address and the document matches them,
   corebank starts the address change, which needs an OTP (returned as ``action``).
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import re
from datetime import datetime
from typing import Any

import httpx

from . import ocr
from .base import BackendError, BackendRequest, BackendResponse
from .config import Settings
from .corebank import CorebankClient, CorebankError
from .ollama import OllamaClient

log = logging.getLogger(__name__)

FIELDS = ["doc_type", "name", "cnic", "address", "city", "bill_amount", "due_date"]
_s = {"type": ["string", "null"]}
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "doc_type": {"type": "string", "enum": ["cnic", "utility_bill", "other"]},
        "name": _s,
        "cnic": _s,
        "address": _s,
        "city": _s,
        "bill_amount": {"type": ["number", "null"]},
        "due_date": _s,
    },
    "required": FIELDS,
}

PROMPT = """Read this document photo. It is either an identity card (CNIC) or a utility
bill. Return JSON only:
- doc_type: "cnic", "utility_bill" or "other"
- name: the holder's or consumer's full name (not the father's name)
- cnic: identity number in the form 12345-1234567-1, or null
- address: street address without the city, or null
- city: city, or null
- bill_amount: amount payable within due date as a number, or null
- due_date: due date as YYYY-MM-DD, or null
Copy text exactly as printed. Use null for anything not visible."""

# The vision model's work grows with image resolution: ~1000 px photos took ~50 s each
# on CPU. Documents stay readable at 768 px on the long side.
MAX_SIDE = int(os.getenv("VISION_MAX_SIDE", "768"))


def shrink(image: bytes, max_side: int = MAX_SIDE) -> bytes:
    """JPEG copy of the image with its long side <= max_side; original if not needed."""
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(image))
        if max(img.size) <= max_side:
            return image
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=90)
        return out.getvalue()
    except Exception:  # noqa: BLE001 - Pillow missing or not an image: send it as is
        return image


CNIC_RE = re.compile(r"^\d{5}-\d{7}-\d$")
ADDRESS_INTENT = re.compile(r"\b(address|moved|shift(ed)?|new (house|home|flat))\b", re.I)


def normalize(raw: dict[str, Any]) -> dict[str, Any]:
    out = {k: raw.get(k) for k in FIELDS}
    for k in ("name", "address", "city"):
        if isinstance(out[k], str):
            out[k] = re.sub(r"\s+", " ", out[k]).strip(" ,") or None
    if out["cnic"]:
        digits = re.sub(r"\D", "", str(out["cnic"]))
        out["cnic"] = f"{digits[:5]}-{digits[5:12]}-{digits[12]}" if len(digits) == 13 else None
    if out["bill_amount"] is not None:
        try:
            out["bill_amount"] = float(str(out["bill_amount"]).replace(",", ""))
        except ValueError:
            out["bill_amount"] = None
    if out["due_date"]:
        out["due_date"] = _iso_date(str(out["due_date"]))
    if out["doc_type"] not in ("cnic", "utility_bill", "other"):
        out["doc_type"] = "other"
    # A city that the model also left inside the address is kept once.
    if out["address"] and out["city"] and out["address"].lower().endswith(out["city"].lower()):
        out["address"] = out["address"][: -len(out["city"])].rstrip(" ,") or out["address"]
    return out


def _iso_date(value: str) -> str | None:
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d-%b-%Y"):
        try:
            return datetime.strptime(value.strip(), fmt).date().isoformat()
        except ValueError:
            continue
    return None


def problems(f: dict[str, Any]) -> list[str]:
    """Why these fields can't be used; empty list means usable."""
    issues = []
    if not f["name"]:
        issues.append("no name")
    if f["doc_type"] == "cnic" and not (f["cnic"] and CNIC_RE.match(f["cnic"])):
        issues.append("no valid CNIC number")
    if f["doc_type"] == "utility_bill" and not f["address"]:
        issues.append("no address")
    if f["doc_type"] == "other":
        issues.append("not a CNIC or utility bill")
    return issues


def _same_name(a: str | None, b: str | None) -> bool:
    def norm(s: str | None) -> list[str]:
        return sorted(re.sub(r"[^a-z ]", "", (s or "").lower()).split())

    return bool(a and b) and norm(a) == norm(b)


class VisionBackend:
    name = "vision"

    def __init__(
        self,
        settings: Settings | None = None,
        ollama: OllamaClient | None = None,
        corebank_transport: httpx.AsyncBaseTransport | None = None,
        use_ocr: bool = True,
    ) -> None:
        self.s = settings or Settings()
        self.ollama = ollama or OllamaClient(self.s.ollama_url, self.s.ollama_timeout)
        self._cb_transport = corebank_transport
        self.use_ocr = use_ocr and ocr.available()

    async def extract(self, image: bytes) -> tuple[dict[str, Any], str, int, int]:
        """Returns (fields, source, tokens_in, tokens_out); source is the model or 'ocr'."""
        model_error = None
        try:
            res = await self.ollama.chat(
                self.s.vision_model,
                [{"role": "user", "content": PROMPT}],
                schema=SCHEMA,
                images=[shrink(image)],
                num_predict=250,
            )
            fields = normalize(res.json())
            if not problems(fields):
                return fields, res.model, res.tokens_in, res.tokens_out
            model_error = ", ".join(problems(fields))
        except BackendError as e:
            model_error = str(e)
        log.warning("vision model unusable (%s), trying OCR fallback", model_error)
        if not self.use_ocr:
            raise BackendError(f"vision model failed ({model_error}) and OCR is not installed")
        lines = await asyncio.to_thread(ocr.read_lines, image)
        return normalize(ocr.parse(lines)), "rapidocr", 0, 0

    async def generate(self, request: BackendRequest) -> BackendResponse:
        if not request.image:
            return BackendResponse(
                text="Please attach a clear photo of your CNIC or a recent utility bill.",
                model=self.s.vision_model,
                reason="vision: no image",
            )
        fields, source, t_in, t_out = await self.extract(request.image)
        issues = problems(fields)
        data: dict[str, Any] = {"fields": fields, "source": source, "issues": issues}
        reason = f"vision: {fields['doc_type']} via {source}"
        if issues:
            return BackendResponse(
                text="I couldn't read that document clearly ("
                + ", ".join(issues)
                + "). Please retake the photo in good light, with the whole document in frame.",
                model=source,
                tokens_in=t_in,
                tokens_out=t_out,
                data=data,
                reason=reason + ", unreadable",
            )

        summary = self._summary(fields)
        action = None
        if request.customer_id:
            async with CorebankClient(
                self.s.corebank_url,
                self.s.corebank_api_key,
                request.customer_id,
                transport=self._cb_transport,
            ) as cb:
                try:
                    text, action, kyc = await self._kyc(cb, request, fields)
                except CorebankError as e:
                    if e.status >= 500:
                        raise BackendError(f"corebank error {e.status}") from e
                    text, kyc = f"{summary} I couldn't update your record: {e.detail}.", None
            data["kyc"] = kyc
        else:
            text = summary + " Please log in if you want to use it to update your details."
        return BackendResponse(
            text=text,
            model=source,
            tokens_in=t_in,
            tokens_out=t_out,
            action=action,
            data=data,
            reason=reason,
        )

    @staticmethod
    def _summary(f: dict[str, Any]) -> str:
        if f["doc_type"] == "cnic":
            parts = [f"I read your CNIC: {f['name']}, number {f['cnic']}"]
        else:
            parts = [f"I read your utility bill in the name of {f['name']}"]
            if f["bill_amount"] is not None:
                parts.append(f"amount PKR {f['bill_amount']:,.0f}")
            if f["due_date"]:
                parts.append(f"due {f['due_date']}")
        if f["address"]:
            parts.append(f"address {f['address']}" + (f", {f['city']}" if f["city"] else ""))
        return ", ".join(parts) + "."

    async def _kyc(
        self, cb: CorebankClient, request: BackendRequest, f: dict[str, Any]
    ) -> tuple[str, dict | None, dict]:
        customer = await cb.get(f"/v1/customers/{cb.customer_id}")
        kyc = {
            "name_match": _same_name(f["name"], customer["full_name"]),
            "cnic_match": None if not f["cnic"] else f["cnic"] == customer["cnic"],
        }
        summary = self._summary(f)
        if not kyc["name_match"] or kyc["cnic_match"] is False:
            return (
                f"{summary} The details don't match the account holder on file, so I can't "
                "use this document. An agent can help if your details have changed.",
                None,
                kyc,
            )
        wants_address = bool(ADDRESS_INTENT.search(request.message or ""))
        if not wants_address:
            return summary + " The details match your account.", None, kyc
        if not (f["address"] and f["city"]):
            return summary + " I couldn't read a full address with city on it.", None, kyc
        same = (
            f["address"].lower() == customer["address"].lower()
            and f["city"].lower() == customer["city"].lower()
        )
        if same:
            return summary + " That's already the address we have for you.", None, kyc
        _, otp = await cb.post(
            f"/v1/customers/{cb.customer_id}/address",
            {"address": f["address"], "city": f["city"]},
        )
        action = {
            "status": "otp_required",
            "challenge_id": otp["challenge_id"],
            "sent_to": otp["sent_to"],
            "expires_at": otp["expires_at"],
        }
        return (
            f"{summary} To change your address to {f['address']}, {f['city']}, enter the "
            f"6-digit code sent to {otp['sent_to']}.",
            action,
            kyc,
        )
