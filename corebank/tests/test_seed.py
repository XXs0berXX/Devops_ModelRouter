from datetime import UTC, datetime

from app.db import connect, init_schema
from app.identifiers import is_valid_iban, is_valid_luhn
from app.seed import seed

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def _seeded(n=30, s=7):
    conn = connect(":memory:")
    init_schema(conn)
    seed(conn, n, s, now=NOW)
    return conn


def test_seed_is_deterministic():
    a = _seeded().execute("SELECT * FROM customers ORDER BY id").fetchall()
    b = _seeded().execute("SELECT * FROM customers ORDER BY id").fetchall()
    assert [tuple(r) for r in a] == [tuple(r) for r in b]
    assert len(a) == 30


def test_balances_match_transaction_history_and_never_go_negative():
    conn = _seeded()
    for acc in conn.execute("SELECT account_no, balance_paisa FROM accounts"):
        rows = conn.execute(
            "SELECT amount_paisa, balance_after_paisa FROM transactions WHERE account_no=?"
            " ORDER BY ts, id",
            (acc["account_no"],),
        ).fetchall()
        running = 0
        for r in rows:
            running += r["amount_paisa"]
            assert running == r["balance_after_paisa"]
            assert running >= 0
        assert running == acc["balance_paisa"]


def test_identifiers_are_well_formed():
    conn = _seeded()
    assert all(is_valid_iban(r[0]) for r in conn.execute("SELECT iban FROM accounts"))
    assert all(is_valid_luhn(r[0]) for r in conn.execute("SELECT pan FROM cards"))


def test_demo_personas_exist():
    conn = _seeded()
    ayesha = conn.execute("SELECT * FROM customers WHERE id='C0001'").fetchone()
    assert ayesha["full_name"] == "Ayesha Khan"
    bal = conn.execute(
        "SELECT balance_paisa FROM accounts WHERE account_no='00010012345678'"
    ).fetchone()[0]
    assert bal == 225_000_50
    statuses = {r[0] for r in conn.execute("SELECT status FROM transfers")}
    assert {"completed", "processing", "failed"} <= statuses
