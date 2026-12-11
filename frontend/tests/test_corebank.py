import httpx
import pytest
from app.corebank import CorebankClient, CorebankError, OtpRejected

from .fakes import Recorder

CUSTOMER = {
    "id": "C0001",
    "full_name": "Ayesha Khan",
    "cnic": "35202-0000000-0",
    "phone": "+923001234567",
    "email": "ayesha@example.pk",
    "date_of_birth": "1990-01-01",
    "address": "1 Mall Road",
    "city": "Lahore",
    "kyc_status": "verified",
}


def make(routes, api_key="k") -> tuple[CorebankClient, Recorder]:
    rec = Recorder(routes)
    return CorebankClient("http://cb", api_key, transport=rec.transport), rec


def test_customer_lookup_sends_key_and_scope():
    cb, rec = make({("GET", "/v1/customers/C0001"): httpx.Response(200, json=CUSTOMER)})
    info = cb.customer("C0001")
    assert (info.full_name, info.phone) == ("Ayesha Khan", "+923001234567")
    assert rec.requests[0].headers["X-API-Key"] == "k"
    assert rec.requests[0].headers["X-Customer-Id"] == "C0001"


def test_no_api_key_header_when_unset():
    cb, rec = make({("GET", "/v1/customers/C0001"): httpx.Response(200, json=CUSTOMER)}, "")
    cb.customer("C0001")
    assert "X-API-Key" not in rec.requests[0].headers


def test_customer_lookup_errors():
    cb, _ = make({("GET", "/v1/customers/C0001"): httpx.ConnectError("refused")})
    with pytest.raises(CorebankError, match="Could not reach"):
        cb.customer("C0001")
    cb, _ = make({})
    with pytest.raises(CorebankError, match="Not Found"):
        cb.customer("C0001")


def test_verify_otp_success_strips_spaces():
    result = {"status": "completed", "action": "block_card", "message": "Blocked", "data": {}}
    cb, rec = make({("POST", "/v1/otp/ch-1/verify"): httpx.Response(200, json=result)})
    assert cb.verify_otp("ch-1", " 123456 ", "C0001")["status"] == "completed"
    assert rec.last_json() == {"code": "123456"}


@pytest.mark.parametrize(
    ("status", "detail"),
    [(400, "Wrong code"), (410, "Code expired"), (423, "Too many attempts"), (409, "Used")],
)
def test_verify_otp_rejections_keep_corebank_message(status, detail):
    cb, _ = make({("POST", "/v1/otp/ch-1/verify"): httpx.Response(status, json={"detail": detail})})
    with pytest.raises(OtpRejected) as exc:
        cb.verify_otp("ch-1", "000000", "C0001")
    assert exc.value.status_code == status
    assert str(exc.value) == detail


def test_verify_otp_bad_format_and_server_error():
    cb, _ = make({("POST", "/v1/otp/ch-1/verify"): httpx.Response(422, json={"detail": []})})
    with pytest.raises(OtpRejected, match="6 digits"):
        cb.verify_otp("ch-1", "12", "C0001")
    cb, _ = make({("POST", "/v1/otp/ch-1/verify"): httpx.Response(500, text="oops")})
    with pytest.raises(CorebankError) as exc:
        cb.verify_otp("ch-1", "123456", "C0001")
    assert not isinstance(exc.value, OtpRejected)


def test_sms_inbox():
    sms = [{"phone": "+923001234567", "message": "Your OTP is 123456", "created_at": "now"}]
    cb, rec = make({("GET", "/v1/dev/sms"): httpx.Response(200, json=sms)})
    assert cb.sms_inbox("+923001234567", "C0001") == sms
    assert rec.requests[0].url.params["phone"] == "+923001234567"


def test_sms_inbox_empty_when_demo_mode_is_off():
    cb, _ = make({})  # corebank answers 404 outside demo mode
    assert cb.sms_inbox("+923001234567", "C0001") == []


def test_cards_and_block_card():
    cards = [{"id": "K1", "last4": "4417", "status": "active"}]
    otp = {"status": "otp_required", "challenge_id": "ch-1", "sent_to": "+92***67"}
    cb, rec = make(
        {
            ("GET", "/v1/customers/C0001/cards"): httpx.Response(200, json=cards),
            ("POST", "/v1/cards/K1/block"): httpx.Response(202, json=otp),
        }
    )
    assert cb.cards("C0001") == cards
    assert cb.block_card("K1", "C0001")["challenge_id"] == "ch-1"
    assert rec.last_json() == {"reason": "customer_request"}
    assert rec.requests[-1].headers["X-Customer-Id"] == "C0001"


def test_block_card_errors():
    cb, _ = make({("POST", "/v1/cards/K1/block"): httpx.Response(409, json={"detail": "Already"})})
    with pytest.raises(CorebankError, match="Already"):
        cb.block_card("K1", "C0001")
    cb, _ = make({})
    with pytest.raises(CorebankError):
        cb.cards("C0001")
