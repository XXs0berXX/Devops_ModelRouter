from fastapi.testclient import TestClient


def test_health_is_open(client):
    r = TestClient(client.app).get("/health")  # no API key
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["customers"] == 20


def test_api_key_required(client):
    r = TestClient(client.app).get("/v1/customers/C0001")
    assert r.status_code == 401
    r = TestClient(client.app, headers={"X-API-Key": "wrong"}).get("/v1/customers/C0001")
    assert r.status_code == 401


def test_customer_lookup(client):
    r = client.get("/v1/customers/lookup", params={"cnic": "42101-1234567-2"})
    assert r.status_code == 200 and r.json()["id"] == "C0001"
    r = client.get("/v1/customers/lookup", params={"account_no": "00020011223344"})
    assert r.json()["id"] == "C0002"
    assert client.get("/v1/customers/lookup").status_code == 400
    assert client.get("/v1/customers/lookup", params={"phone": "+920000000000"}).status_code == 404


def test_accounts_and_balance(ayesha):
    accounts = ayesha.get("/v1/customers/C0001/accounts").json()
    assert {a["account_no"] for a in accounts} == {"00010012345678", "00010087654321"}
    bal = ayesha.get("/v1/accounts/00010012345678/balance").json()
    assert bal["balance"] == 225000.50 and bal["currency"] == "PKR"


def test_transactions_latest_first(ayesha):
    txns = ayesha.get("/v1/accounts/00010012345678/transactions", params={"limit": 5}).json()
    assert len(txns) == 5
    assert txns[0]["description"].startswith("ATM CASH WITHDRAWAL - ATM ID 4471")
    assert txns[0]["amount"] == -20000.0
    assert [t["ts"] for t in txns] == sorted((t["ts"] for t in txns), reverse=True)


def test_cards_never_expose_full_pan(ayesha):
    cards = ayesha.get("/v1/customers/C0001/cards").json()
    assert len(cards) == 2
    for c in cards:
        assert "pan" not in c and "****" in c["masked_pan"] and len(c["last4"]) == 4


def test_transfer_status(ayesha):
    transfers = ayesha.get("/v1/customers/C0001/transfers").json()
    assert {t["status"] for t in transfers} == {"completed", "processing"}
    one = ayesha.get(f"/v1/transfers/{transfers[0]['id']}").json()
    assert one["id"] == transfers[0]["id"]


def test_customer_scope_blocks_other_customers(ayesha):
    assert ayesha.get("/v1/customers/C0002").status_code == 404
    assert ayesha.get("/v1/accounts/00020011223344/balance").status_code == 404
    assert ayesha.get("/v1/customers/C0002/cards").status_code == 404
    assert ayesha.post("/v1/cards/K0003/block", json={"reason": "lost"}).status_code == 404


def test_unknown_records_404(client):
    assert client.get("/v1/customers/C9999").status_code == 404
    assert client.get("/v1/accounts/99999999999999/balance").status_code == 404
    assert client.get("/v1/transfers/TRFNOPE").status_code == 404


def test_dispute_for_atm_case(ayesha):
    txn = ayesha.get("/v1/accounts/00010012345678/transactions", params={"limit": 1}).json()[0]
    r = ayesha.post(
        "/v1/disputes",
        json={
            "customer_id": "C0001",
            "account_no": "00010012345678",
            "transaction_id": txn["id"],
            "category": "atm_cash_not_dispensed",
            "description": "ATM gave no cash but my account was debited",
        },
    )
    assert r.status_code == 201
    assert r.json()["id"].startswith("CMP") and r.json()["status"] == "open"


def test_metrics_exposed(client):
    client.get("/health")
    body = client.get("/metrics").text
    assert "corebank_requests_total" in body
