from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import fake_ollama

from backends import ocr
from backends.base import BackendError, BackendRequest
from backends.vision import VisionBackend, normalize, problems

pytestmark = pytest.mark.anyio  # async tests run on asyncio (anyio comes with httpx)

IMAGES = Path(__file__).resolve().parents[1] / "eval" / "vision"
PNG = b"\x89PNG fake bytes"


def doc(**kw):
    base = dict.fromkeys(["doc_type", "name", "cnic", "address", "city", "bill_amount", "due_date"])
    base.update(kw)
    return base


def test_normalize_cleans_fields():
    got = normalize(
        doc(
            doc_type="utility_bill",
            name="  Ayesha   Khan ",
            cnic="42101 1234567 2",
            address="House 21, Street 3, Karachi",
            city="Karachi",
            bill_amount="8,450",
            due_date="24/12/2026",
        )
    )
    assert got["name"] == "Ayesha Khan"
    assert got["cnic"] == "42101-1234567-2"
    assert got["address"] == "House 21, Street 3"
    assert got["bill_amount"] == 8450.0
    assert got["due_date"] == "2026-12-24"


def test_problems():
    assert problems(normalize(doc(doc_type="cnic", name="A B", cnic="123"))) == [
        "no valid CNIC number"
    ]
    assert "not a CNIC or utility bill" in problems(normalize(doc(doc_type="other", name="x")))


async def test_no_image_asks_for_one(settings):
    v = VisionBackend(settings, ollama=fake_ollama(), use_ocr=False)
    resp = await v.generate(BackendRequest(message="update my address", customer_id="C0001"))
    assert "photo" in resp.text


async def test_image_goes_to_ollama_only(settings):
    seen = []

    def chat(body):
        seen.append(body)
        return doc(doc_type="cnic", name="Ayesha Khan", cnic="42101-1234567-2")

    v = VisionBackend(settings, ollama=fake_ollama(chat=chat), use_ocr=False)
    resp = await v.generate(BackendRequest(message="here's my id", image=PNG))
    assert seen[0]["messages"][-1]["images"]  # base64 image in the Ollama call
    assert seen[0]["model"] == settings.vision_model
    assert "42101-1234567-2" in resp.text


async def test_address_update_with_matching_bill_starts_otp(settings, corebank_transport):
    bill = doc(
        doc_type="utility_bill",
        name="Ayesha Khan",
        address="House 21, Street 3, Block 2, PECHS",
        city="Karachi",
        bill_amount=8450,
        due_date="2026-12-24",
    )
    v = VisionBackend(
        settings,
        ollama=fake_ollama(chat=lambda b: bill),
        corebank_transport=corebank_transport,
        use_ocr=False,
    )
    resp = await v.generate(
        BackendRequest(message="I want to update my address", customer_id="C0001", image=PNG)
    )
    assert resp.action and resp.action["status"] == "otp_required"
    assert "demo_code" not in json.dumps(resp.model_dump())
    assert resp.data["kyc"] == {"name_match": True, "cnic_match": None}
    assert "PECHS" in resp.text


async def test_someone_elses_document_is_refused(settings, corebank_transport):
    other = doc(doc_type="cnic", name="Bilal Ahmed", cnic="35202-7654321-3", address="x", city="y")
    v = VisionBackend(
        settings,
        ollama=fake_ollama(chat=lambda b: other),
        corebank_transport=corebank_transport,
        use_ocr=False,
    )
    resp = await v.generate(
        BackendRequest(message="update my address", customer_id="C0001", image=PNG)
    )
    assert resp.action is None
    assert "don't match" in resp.text
    assert resp.data["kyc"]["name_match"] is False


async def test_model_down_without_ocr_raises(settings):
    v = VisionBackend(settings, ollama=fake_ollama(fail=True), use_ocr=False)
    with pytest.raises(BackendError):
        await v.generate(BackendRequest(message="", image=PNG))


@pytest.mark.skipif(not ocr.available(), reason="rapidocr_onnxruntime not installed")
async def test_model_down_uses_ocr_fallback(settings):
    v = VisionBackend(settings, ollama=fake_ollama(fail=True))
    image = (IMAGES / "bill_01.jpg").read_bytes()
    resp = await v.generate(BackendRequest(message="", image=image))
    assert resp.model == "rapidocr"
    assert resp.data["fields"]["bill_amount"] == 8450.0
    assert resp.data["fields"]["due_date"] == "2026-12-24"


def test_ocr_parse_labels_without_spaces():
    lines = [
        "ConsumerName",
        "AyeshaKhan",
        "Address",
        "House21,Street3",
        "City",
        "Karachi",
        "DueDate",
        "2026-12-24",
        "AmountPayableWithinDueDate",
        "PKR 8,450",
    ]
    got = ocr.parse(lines)
    assert got["name"] == "Ayesha Khan"
    assert got["address"] == "House 21, Street 3"
    assert got["bill_amount"] == 8450.0
    assert got["doc_type"] == "utility_bill"


def test_synthetic_images_are_labelled():
    labels = [json.loads(x) for x in (IMAGES / "labels.jsonl").read_text().splitlines()]
    assert len(labels) == 20
    assert all((IMAGES / r["file"]).exists() for r in labels)


def test_shrink_limits_long_side_and_keeps_small_images():
    import io

    from PIL import Image

    from backends.vision import shrink

    big = (IMAGES / "bill_01.jpg").read_bytes()
    small = shrink(big, 768)
    assert max(Image.open(io.BytesIO(small)).size) == 768
    assert shrink(small, 768) == small  # already small: unchanged
    assert shrink(PNG, 768) == PNG  # not an image: sent as is
