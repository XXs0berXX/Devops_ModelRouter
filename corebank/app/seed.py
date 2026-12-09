"""Synthetic seed data for Rahbar Bank.

Run as `python -m app.seed [--reset]`. The first customers are fixed demo
personas with predictable data for the live demo; the rest are random but
reproducible (seeded RNG).
"""

from __future__ import annotations

import argparse
import random
import sqlite3
from datetime import UTC, datetime, timedelta

from .config import get_settings
from .db import connect, drop_all, init_schema, transaction
from .identifiers import make_cnic, make_iban, make_pan, make_phone

MALE = [
    "Ahmed",
    "Ali",
    "Hamza",
    "Usman",
    "Bilal",
    "Faisal",
    "Imran",
    "Kamran",
    "Saad",
    "Zain",
    "Hassan",
    "Omar",
    "Talha",
    "Junaid",
    "Asad",
    "Fahad",
    "Waqas",
    "Shahzaib",
]
FEMALE = [
    "Ayesha",
    "Fatima",
    "Zainab",
    "Maryam",
    "Hira",
    "Sana",
    "Amna",
    "Mahnoor",
    "Iqra",
    "Rabia",
    "Sadia",
    "Noor",
    "Areeba",
    "Zarmeen",
    "Rejaa",
    "Ammara",
]
LAST = [
    "Khan",
    "Ahmed",
    "Malik",
    "Qureshi",
    "Siddiqui",
    "Butt",
    "Chaudhry",
    "Raza",
    "Sheikh",
    "Hussain",
    "Javed",
    "Iqbal",
    "Mirza",
    "Abbasi",
    "Shah",
    "Baig",
    "Rana",
    "Akhtar",
]
CITIES = {
    "Karachi": [
        "Block 13-D, Gulshan-e-Iqbal",
        "Phase 6, DHA",
        "Block 5, Clifton",
        "North Nazimabad Block H",
    ],
    "Lahore": ["Model Town Block C", "Gulberg III", "Johar Town Block R", "DHA Phase 5"],
    "Islamabad": ["Sector F-7/2", "Sector G-11/3", "Sector I-8/4", "Bahria Enclave"],
    "Rawalpindi": ["Satellite Town Block A", "Bahria Town Phase 7", "Chaklala Scheme III"],
    "Faisalabad": ["Peoples Colony No. 1", "Madina Town", "Susan Road"],
    "Multan": ["Gulgasht Colony", "Cantt Area", "Shah Rukn-e-Alam Colony"],
    "Peshawar": ["Hayatabad Phase 3", "University Town", "Saddar Road"],
}
MERCHANTS = [
    ("Imtiaz Supermarket", "POS"),
    ("Daraz.pk", "ECOM"),
    ("Shell Petrol", "POS"),
    ("Foodpanda", "ECOM"),
    ("K-Electric Bill", "BILL"),
    ("SSGC Bill", "BILL"),
    ("Jazz Load", "BILL"),
    ("Careem", "ECOM"),
    ("Al-Fatah Store", "POS"),
    ("Netflix", "ECOM"),
    ("LESCO Bill", "BILL"),
    ("Hyperstar", "POS"),
]
BRANCHES = ["0101", "0207", "0315", "0422", "0530"]

# Fixed personas the demo script relies on. Keep in sync with corebank/README.md.
DEMO_CUSTOMERS = [
    {
        "id": "C0001",
        "full_name": "Ayesha Khan",
        "cnic": "42101-1234567-2",
        "phone": "+923001234567",
        "email": "ayesha.khan@example.pk",
        "dob": "1994-03-12",
        "address": "House 12, Block 13-D, Gulshan-e-Iqbal",
        "city": "Karachi",
        "accounts": [
            ("00010012345678", "current", 225_000_50),
            ("00010087654321", "savings", 1_250_000_00),
        ],
    },
    {
        "id": "C0002",
        "full_name": "Bilal Ahmed",
        "cnic": "35202-7654321-3",
        "phone": "+923211234567",
        "email": "bilal.ahmed@example.pk",
        "dob": "1988-11-02",
        "address": "House 45, Gulberg III",
        "city": "Lahore",
        "accounts": [("00020011223344", "current", 18_500_00)],
    },
    {
        "id": "C0003",
        "full_name": "Fatima Malik",
        "cnic": "61101-2468024-6",
        "phone": "+923331234567",
        "email": "fatima.malik@example.pk",
        "dob": "1999-07-25",
        "address": "House 7, Street 22, Sector F-7/2",
        "city": "Islamabad",
        "accounts": [("00030055667788", "asaan", 3_200_00)],
    },
]


# Demo story: Ayesha's ATM withdrawal that dispensed no cash (complaint route).
# Each entry: (age, description, channel, amount_paisa).
DEMO_EVENTS = {
    "00010012345678": [
        (timedelta(minutes=30), "ATM CASH WITHDRAWAL - ATM ID 4471 SADDAR", "ATM", -20_000_00),
    ],
}


def _iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat()


class Seeder:
    def __init__(self, conn: sqlite3.Connection, rng: random.Random, now: datetime):
        self.conn = conn
        self.rng = rng
        self.now = now
        self.card_seq = 0
        self.ref_seq = 0

    def ref(self, prefix: str) -> str:
        self.ref_seq += 1
        return f"{prefix}{self.now:%y%m%d}{self.ref_seq:06d}"

    def customer(self, cid, name, cnic, phone, email, dob, address, city):
        self.conn.execute(
            "INSERT INTO customers VALUES (?,?,?,?,?,?,?,?, 'verified', ?)",
            (
                cid,
                name,
                cnic,
                phone,
                email,
                dob,
                address,
                city,
                _iso(self.now - timedelta(days=self.rng.randint(400, 3000))),
            ),
        )

    def account(self, cid, account_no, acc_type, target_balance_paisa, extra_events=()):
        opened = self.now - timedelta(days=self.rng.randint(200, 2500))
        self.conn.execute(
            "INSERT INTO accounts VALUES (?,?,?,?, 'PKR', 0, 'active', ?, ?)",
            (
                account_no,
                make_iban(account_no),
                cid,
                acc_type,
                self.rng.choice(BRANCHES),
                _iso(opened),
            ),
        )
        events = [(self.now - age, d, ch, amt) for age, d, ch, amt in extra_events]
        self._history(account_no, target_balance_paisa, events)
        network = self.rng.choice(["Visa", "Mastercard", "PayPak"])
        self.card_seq += 1
        exp = self.now + timedelta(days=self.rng.randint(120, 1400))
        self.conn.execute(
            "INSERT INTO cards (id, account_no, customer_id, pan, network, expiry)"
            " VALUES (?,?,?,?,?,?)",
            (
                f"K{self.card_seq:04d}",
                account_no,
                cid,
                make_pan(self.rng, network),
                network,
                f"{exp:%m/%y}",
            ),
        )

    def _history(self, account_no: str, target_balance: int, events: list) -> None:
        """Generate 90 days of transactions that end at the target balance."""
        rng = self.rng
        for month_back in (2, 1, 0):
            day = self.now - timedelta(days=30 * month_back + rng.randint(1, 4))
            events.append(
                (
                    day.replace(hour=9),
                    "SALARY CREDIT - ACME PVT LTD",
                    "IBFT",
                    rng.randint(80_000, 250_000) * 100,
                )
            )
        for _ in range(rng.randint(15, 30)):
            merchant, channel = rng.choice(MERCHANTS)
            ts = self.now - timedelta(
                days=rng.randint(1, 89), hours=rng.randint(0, 23), minutes=rng.randint(0, 59)
            )
            events.append((ts, merchant.upper(), channel, -rng.randint(300, 15_000) * 100))
        for _ in range(rng.randint(1, 4)):
            ts = self.now - timedelta(days=rng.randint(1, 89), hours=rng.randint(8, 22))
            amount = -rng.choice([5, 10, 20, 25]) * 1000_00
            events.append((ts, "ATM CASH WITHDRAWAL", "ATM", amount))
        events.sort(key=lambda e: e[0])
        # Keep every running balance >= PKR 1,000: if the opening balance would be too
        # low, add an outgoing transfer just before the most recent day so the closing
        # balance still matches the target.
        running = lowest = 0
        for e in events:
            running += e[3]
            lowest = min(lowest, running)
        floor = 1_000_00
        opening = target_balance - sum(e[3] for e in events)
        if opening + lowest < floor:
            deficit = floor - lowest - opening
            events.append(
                (
                    self.now - timedelta(hours=12),
                    "IBFT TO OWN ACCOUNT - OTHER BANK",
                    "IBFT",
                    -deficit,
                )
            )
            events.sort(key=lambda e: e[0])
            opening += deficit
        self.conn.execute(
            "INSERT INTO transactions (account_no, ts, description, channel, amount_paisa,"
            " balance_after_paisa, status, reference) VALUES (?,?,?,?,?,?, 'posted', ?)",
            (
                account_no,
                _iso(self.now - timedelta(days=90)),
                "OPENING BALANCE B/F",
                "SYSTEM",
                opening,
                opening,
                self.ref("OB"),
            ),
        )
        balance = opening
        for ts, desc, channel, amount in events:
            balance += amount
            self.conn.execute(
                "INSERT INTO transactions (account_no, ts, description, channel, amount_paisa,"
                " balance_after_paisa, status, reference) VALUES (?,?,?,?,?,?, 'posted', ?)",
                (account_no, _iso(ts), desc, channel, amount, balance, self.ref("TX")),
            )
        self.conn.execute(
            "UPDATE accounts SET balance_paisa=? WHERE account_no=?", (balance, account_no)
        )

    def transfer(self, cid, from_acc, to_iban, name, amount_paisa, status, detail, days_ago):
        ts = _iso(self.now - timedelta(days=days_ago))
        self.conn.execute(
            "INSERT INTO transfers VALUES (?,?,?,?,?,?,?,?,?,?)",
            (self.ref("TRF"), cid, from_acc, to_iban, name, amount_paisa, status, detail, ts, ts),
        )


def seed(
    conn: sqlite3.Connection,
    n_customers: int = 50,
    seed_value: int = 42,
    now: datetime | None = None,
) -> int:
    """Populate an empty database. Returns the number of customers created."""
    rng = random.Random(seed_value)
    now = now or datetime.now(UTC)
    s = Seeder(conn, rng, now)
    with transaction(conn):
        for c in DEMO_CUSTOMERS:
            s.customer(
                c["id"],
                c["full_name"],
                c["cnic"],
                c["phone"],
                c["email"],
                c["dob"],
                c["address"],
                c["city"],
            )
            for acc_no, acc_type, bal in c["accounts"]:
                s.account(c["id"], acc_no, acc_type, bal, DEMO_EVENTS.get(acc_no, ()))
        # Demo story: transfers in each status for "where is my transfer?" questions.
        s.transfer(
            "C0001",
            "00010012345678",
            make_iban("00020011223344"),
            "Bilal Ahmed",
            15_000_00,
            "completed",
            "Credited to beneficiary",
            6,
        )
        s.transfer(
            "C0001",
            "00010012345678",
            "PK36SCBL0000001123456702",
            "Hira Siddiqui",
            50_000_00,
            "processing",
            "Awaiting beneficiary bank confirmation",
            1,
        )
        s.transfer(
            "C0002",
            "00020011223344",
            "PK24MEZN0000000102345678",
            "Usman Raza",
            25_000_00,
            "failed",
            "Beneficiary account title mismatch; funds reversed",
            3,
        )

        for i in range(len(DEMO_CUSTOMERS) + 1, n_customers + 1):
            female = rng.random() < 0.45
            first = rng.choice(FEMALE if female else MALE)
            last = rng.choice(LAST)
            city = rng.choice(list(CITIES))
            cid = f"C{i:04d}"
            dob = _iso(now - timedelta(days=rng.randint(19 * 365, 70 * 365)))[:10]
            s.customer(
                cid,
                f"{first} {last}",
                make_cnic(rng, female),
                make_phone(rng),
                f"{first.lower()}.{last.lower()}{i}@example.pk",
                dob,
                f"House {rng.randint(1, 400)}, {rng.choice(CITIES[city])}",
                city,
            )
            for _ in range(rng.choice([1, 1, 2])):
                acc_no = f"{rng.randrange(10**14):014d}"
                s.account(
                    cid,
                    acc_no,
                    rng.choice(["current", "savings", "asaan"]),
                    rng.randint(500, 3_000_000) * 100,
                )
            if rng.random() < 0.3:
                acc = conn.execute(
                    "SELECT account_no FROM accounts WHERE customer_id=?", (cid,)
                ).fetchone()[0]
                s.transfer(
                    cid,
                    acc,
                    make_iban(f"{rng.randrange(10**14):014d}"),
                    f"{rng.choice(MALE + FEMALE)} {rng.choice(LAST)}",
                    rng.randint(1_000, 100_000) * 100,
                    rng.choice(["completed", "completed", "processing", "failed"]),
                    None,
                    rng.randint(0, 20),
                )
    return n_customers


def ensure_seeded(conn: sqlite3.Connection, n_customers: int, seed_value: int) -> bool:
    init_schema(conn)
    count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
    if count:
        return False
    seed(conn, n_customers, seed_value)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the Rahbar Bank mock database")
    parser.add_argument("--reset", action="store_true", help="drop all tables first")
    args = parser.parse_args()
    settings = get_settings()
    conn = connect(settings.db_path)
    if args.reset:
        drop_all(conn)
    created = ensure_seeded(conn, settings.seed_customers, settings.seed)
    print("seeded" if created else "already seeded", settings.db_path)


if __name__ == "__main__":
    main()
