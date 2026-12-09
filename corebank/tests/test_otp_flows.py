from app.identifiers import make_iban


def _start_block(c, card="K0001"):
    r = c.post(f"/v1/cards/{card}/block", json={"reason": "lost"})
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["status"] == "otp_required" and body["sent_to"].endswith("567")
    return body


def test_block_card_needs_otp(ayesha):
    ch = _start_block(ayesha)
    # Nothing changed yet
    assert ayesha.get("/v1/cards/K0001").json()["status"] == "active"
    r = ayesha.post(f"/v1/otp/{ch['challenge_id']}/verify", json={"code": ch["demo_code"]})
    assert r.status_code == 200, r.text
    assert r.json()["data"]["card_status"] == "blocked"
    card = ayesha.get("/v1/cards/K0001").json()
    assert card["status"] == "blocked" and card["blocked_reason"] == "lost"
    # Lost cards cannot be unblocked; blocking twice is a conflict
    assert ayesha.post("/v1/cards/K0001/block", json={}).status_code == 409
    assert ayesha.post("/v1/cards/K0001/unblock").status_code == 409


def test_otp_cannot_be_replayed(ayesha):
    ch = _start_block(ayesha)
    url = f"/v1/otp/{ch['challenge_id']}/verify"
    assert ayesha.post(url, json={"code": ch["demo_code"]}).status_code == 200
    assert ayesha.post(url, json={"code": ch["demo_code"]}).status_code == 409


def test_wrong_otp_locks_after_three_attempts(ayesha):
    ch = _start_block(ayesha)
    url = f"/v1/otp/{ch['challenge_id']}/verify"
    wrong = "000000" if ch["demo_code"] != "000000" else "111111"
    assert ayesha.post(url, json={"code": wrong}).status_code == 400
    assert ayesha.post(url, json={"code": wrong}).status_code == 400
    assert ayesha.post(url, json={"code": wrong}).status_code == 423
    # Even the right code no longer works
    assert ayesha.post(url, json={"code": ch["demo_code"]}).status_code == 423
    assert ayesha.get("/v1/cards/K0001").json()["status"] == "active"


def test_expired_otp(ayesha, monkeypatch):
    monkeypatch.setenv("COREBANK_OTP_TTL", "-1")
    ch = _start_block(ayesha)
    r = ayesha.post(f"/v1/otp/{ch['challenge_id']}/verify", json={"code": ch["demo_code"]})
    assert r.status_code == 410


def test_sms_outbox_has_the_code(ayesha):
    ch = _start_block(ayesha)
    sms = ayesha.get("/v1/dev/sms", params={"phone": "+923001234567"}).json()
    assert ch["demo_code"] in sms[0]["message"]


def test_demo_mode_off_hides_codes(ayesha, monkeypatch):
    monkeypatch.setenv("COREBANK_DEMO_MODE", "false")
    ch = _start_block(ayesha)
    assert ch["demo_code"] is None
    assert ayesha.get("/v1/dev/sms", params={"phone": "+923001234567"}).status_code == 404


def test_internal_transfer_moves_money_atomically(ayesha, client):
    to_iban = make_iban("00020011223344")
    r = ayesha.post(
        "/v1/transfers",
        json={
            "from_account": "00010012345678",
            "to_iban": to_iban,
            "beneficiary_name": "Bilal Ahmed",
            "amount": 5000,
        },
    )
    assert r.status_code == 202
    ch = r.json()
    r = ayesha.post(f"/v1/otp/{ch['challenge_id']}/verify", json={"code": ch["demo_code"]})
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["transfer_status"] == "completed" and data["new_balance"] == 220000.50
    assert ayesha.get("/v1/accounts/00010012345678/balance").json()["balance"] == 220000.50
    client.headers.pop("X-Customer-Id")
    assert client.get("/v1/accounts/00020011223344/balance").json()["balance"] == 23500.0
    t = client.get(f"/v1/transfers/{data['transfer_id']}").json()
    assert t["status"] == "completed"


def test_external_transfer_is_processing(ayesha):
    r = ayesha.post(
        "/v1/transfers",
        json={
            "from_account": "00010012345678",
            "to_iban": "PK36SCBL0000001123456702",
            "beneficiary_name": "Hira Siddiqui",
            "amount": 1000,
        },
    )
    ch = r.json()
    r = ayesha.post(f"/v1/otp/{ch['challenge_id']}/verify", json={"code": ch["demo_code"]})
    assert r.json()["data"]["transfer_status"] == "processing"


def test_transfer_validation(ayesha):
    base = {"from_account": "00010012345678", "beneficiary_name": "X Y"}
    bad_iban = ayesha.post(
        "/v1/transfers", json={**base, "to_iban": "PK00RAHB0000000000000000", "amount": 10}
    )
    assert bad_iban.status_code == 422
    too_much = ayesha.post(
        "/v1/transfers", json={**base, "to_iban": make_iban("00020011223344"), "amount": 9_000_000}
    )
    assert too_much.status_code == 422 and "Insufficient" in too_much.json()["detail"]
    over_limit = ayesha.post(
        "/v1/transfers",
        json={
            "from_account": "00010087654321",
            "beneficiary_name": "X Y",
            "to_iban": make_iban("00020011223344"),
            "amount": 600_000,
        },
    )
    assert over_limit.status_code == 422 and "limit" in over_limit.json()["detail"]


def test_balance_rechecked_at_verify_time(ayesha):
    to_iban = make_iban("00020011223344")
    body = {
        "from_account": "00010012345678",
        "to_iban": to_iban,
        "beneficiary_name": "Bilal Ahmed",
        "amount": 200_000,
    }
    first = ayesha.post("/v1/transfers", json=body).json()
    second = ayesha.post("/v1/transfers", json=body).json()
    ok = ayesha.post(f"/v1/otp/{first['challenge_id']}/verify", json={"code": first["demo_code"]})
    assert ok.status_code == 200
    r = ayesha.post(f"/v1/otp/{second['challenge_id']}/verify", json={"code": second["demo_code"]})
    assert r.status_code == 422  # only ~25k left


def test_address_update_flow(ayesha):
    r = ayesha.post(
        "/v1/customers/C0001/address",
        json={"address": "Flat 3, Block 2, Clifton", "city": "Karachi"},
    )
    ch = r.json()
    ayesha.post(f"/v1/otp/{ch['challenge_id']}/verify", json={"code": ch["demo_code"]})
    assert ayesha.get("/v1/customers/C0001").json()["address"] == "Flat 3, Block 2, Clifton"


def test_other_customer_cannot_verify_challenge(ayesha):
    ch = _start_block(ayesha)
    ayesha.headers["X-Customer-Id"] = "C0002"
    r = ayesha.post(f"/v1/otp/{ch['challenge_id']}/verify", json={"code": ch["demo_code"]})
    assert r.status_code == 404
