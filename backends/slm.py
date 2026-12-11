"""SLM route: card and account queries, on-prem only.

Flow (project plan, "money movement stays deterministic"):
  1. qwen2.5:3b extracts intent + details as JSON (Ollama structured output).
  2. Code checks every extracted value against the message and the customer's own
     records. The model never picks an amount, IBAN or card the customer did not say.
  3. Code calls the mock core-banking API. Anything that changes an account comes
     back as 202 otp_required; we pass the challenge on as ``action``.
  4. The reply is a fixed template filled with corebank's numbers, so a balance or
     status in a reply always comes from the core system, never from the model.

If Ollama is down, step 1 falls back to keyword rules (reason says so), so account
queries keep working; anything ambiguous is asked back to the customer.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

from .base import BackendError, BackendRequest, BackendResponse
from .config import Settings
from .corebank import CorebankClient, CorebankError
from .ollama import OllamaClient

log = logging.getLogger(__name__)

INTENTS = [
    "balance",
    "block_card",
    "unblock_card",
    "card_status",
    "transfer_status",
    "recent_transactions",
    "transfer_money",
    "unknown",
]
BLOCK_REASONS = ["lost", "stolen", "damaged", "suspicious_activity", "customer_request"]

_nullable_str = {"type": ["string", "null"]}
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": INTENTS},
        "card_last4": _nullable_str,
        "account_last4": _nullable_str,
        "transfer_id": _nullable_str,
        "amount": {"type": ["number", "null"]},
        "to_iban": _nullable_str,
        "beneficiary_name": _nullable_str,
        "block_reason": {"type": ["string", "null"], "enum": [*BLOCK_REASONS, None]},
    },
    "required": [
        "intent",
        "card_last4",
        "account_last4",
        "transfer_id",
        "amount",
        "to_iban",
        "beneficiary_name",
        "block_reason",
    ],
}

SYSTEM = """You extract structured data from a Rahbar Bank customer's message.
Return JSON only, matching the schema. Use null for anything the customer did not say.
Never invent numbers, IBANs, names or card digits.

intent:
- balance: asks how much money is in an account
- block_card: wants a card blocked, frozen, stopped, or says it is lost/stolen
- unblock_card: wants a blocked card turned back on
- card_status: asks whether a card is active/blocked, or its expiry
- transfer_status: asks where a transfer/payment/IBFT is, or if it went through
- recent_transactions: asks for recent transactions, statement, last payments
- transfer_money: wants to send money to someone
- unknown: anything else

card_last4 / account_last4: the last 4 digits if the customer mentions them.
transfer_id: an id like TRF261210000129 if given.
block_reason: lost, stolen, damaged, suspicious_activity or customer_request.

Examples:
"I lost my debit card ending 7046, block it" ->
{"intent":"block_card","card_last4":"7046","account_last4":null,"transfer_id":null,
 "amount":null,"to_iban":null,"beneficiary_name":null,"block_reason":"lost"}
"what's the balance in my savings account" ->
{"intent":"balance","card_last4":null,"account_last4":null,"transfer_id":null,
 "amount":null,"to_iban":null,"beneficiary_name":null,"block_reason":null}
"""

# ---------------------------------------------------------------- keyword fallback
_RULES = [
    ("unblock_card", r"\b(unblock|re-?activate|turn (it )?back on|enable my card)\b"),
    ("block_card", r"\b(block|freeze|lost|stolen|stop my card)\b"),
    ("transfer_money", r"\b(send|transfer)\b.*\b(to|pkr|rs\.?)\b.*\bPK\d{2}"),
    ("transfer_status", r"\b(transfer|payment|ibft|sent money|remittance)\b"),
    ("recent_transactions", r"\b(transactions?|statement|last payments?|spent|history)\b"),
    ("balance", r"\b(balance|how much (money )?(do i have|is in|in my))\b"),
    ("card_status", r"\b(card)\b.*\b(status|active|blocked|expir\w*)\b"),
]


def keyword_extract(message: str) -> dict[str, Any]:
    t = message.lower()
    intent = next((name for name, p in _RULES if re.search(p, t, re.IGNORECASE)), "unknown")
    out: dict[str, Any] = dict.fromkeys(SCHEMA["required"])
    out["intent"] = intent
    if m := re.search(r"(?:ending|ends with|last (?:4|four) digits)\D{0,5}(\d{4})\b", t):
        out["card_last4" if "card" in t else "account_last4"] = m.group(1)
    if m := re.search(r"\bTRF\d{6,}\b", message, re.IGNORECASE):
        out["transfer_id"] = m.group(0).upper()
    if intent == "block_card":
        out["block_reason"] = next(
            (r for r in ("lost", "stolen", "damaged") if r in t), "customer_request"
        )
    return out


# ---------------------------------------------------------------- validation
_IBAN = re.compile(r"PK\d{2}[A-Z]{4}\d{16}", re.IGNORECASE)


def _numbers_in(message: str) -> set[float]:
    found: set[float] = set()
    for raw, k in re.findall(r"(\d[\d,]*(?:\.\d+)?)\s*(k|thousand|lac|lakh)?\b", message, re.I):
        try:
            value = float(raw.replace(",", ""))
        except ValueError:
            continue
        mult = {"k": 1e3, "thousand": 1e3, "lac": 1e5, "lakh": 1e5}.get(k.lower(), 1)
        found.add(value * mult)
    return found


def sanitize(extracted: dict[str, Any], message: str) -> dict[str, Any]:
    """Drop any value the customer did not actually say (anti-hallucination)."""
    out = dict.fromkeys(SCHEMA["required"])
    out.update({k: v for k, v in extracted.items() if k in out})
    if out["intent"] not in INTENTS:
        out["intent"] = "unknown"
    for key in ("card_last4", "account_last4"):
        v = out[key]
        # Must be a standalone 4-digit group in the message, not part of a longer number.
        if v is not None and not (
            re.fullmatch(r"\d{4}", str(v)) and re.search(rf"(?<!\d){v}(?!\d)", message)
        ):
            out[key] = None
    if out["transfer_id"] and out["transfer_id"].upper() not in message.upper():
        out["transfer_id"] = None
    if out["to_iban"]:
        iban = re.sub(r"\s", "", out["to_iban"]).upper()
        compact = re.sub(r"\s", "", message).upper()
        out["to_iban"] = iban if _IBAN.fullmatch(iban) and iban in compact else None
    if out["amount"] is not None and float(out["amount"]) not in _numbers_in(message):
        out["amount"] = None
    if out["beneficiary_name"] and out["beneficiary_name"].lower() not in message.lower():
        out["beneficiary_name"] = None
    if out["block_reason"] not in BLOCK_REASONS:
        out["block_reason"] = "customer_request" if out["intent"] == "block_card" else None
    return out


# ---------------------------------------------------------------- formatting
def pkr(amount: float) -> str:
    return f"PKR {amount:,.2f}"


def _acct_label(a: dict) -> str:
    return f"{a['type']} account ending {a['account_no'][-4:]}"


def _card_label(c: dict) -> str:
    return f"{c['network']} card ending {c['last4']}"


def _public_action(otp: dict) -> dict[str, Any]:
    # Contract §1: copy challenge_id, sent_to, expires_at. Never demo_code.
    return {
        "status": "otp_required",
        "challenge_id": otp["challenge_id"],
        "sent_to": otp["sent_to"],
        "expires_at": otp["expires_at"],
    }


# ---------------------------------------------------------------- backend
class SLMBackend:
    name = "slm"

    def __init__(
        self,
        settings: Settings | None = None,
        ollama: OllamaClient | None = None,
        corebank_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.s = settings or Settings()
        self.ollama = ollama or OllamaClient(self.s.ollama_url, self.s.ollama_timeout)
        self._cb_transport = corebank_transport

    async def extract(self, message: str) -> tuple[dict[str, Any], int, int, str, str]:
        """Returns (fields, tokens_in, tokens_out, model, source)."""
        try:
            res = await self.ollama.chat(
                self.s.slm_model,
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": message}],
                schema=SCHEMA,
                num_predict=200,
            )
            fields = sanitize(res.json(), message)
            return fields, res.tokens_in, res.tokens_out, res.model, "model"
        except BackendError as e:
            log.warning("SLM extraction failed, using keyword rules: %s", e)
            return sanitize(keyword_extract(message), message), 0, 0, "keyword-rules", "rules"

    async def generate(self, request: BackendRequest) -> BackendResponse:
        fields, t_in, t_out, model, source = await self.extract(request.message)
        intent = fields["intent"]
        reason = f"intent={intent}" + ("" if source == "model" else " (keyword rules)")

        if not request.customer_id:
            return BackendResponse(
                text="Please log in to the Rahbar Bank app first so I can look at your account.",
                model=model,
                tokens_in=t_in,
                tokens_out=t_out,
                reason=reason + ", not_logged_in",
                data={"fields": fields},
            )

        async with CorebankClient(
            self.s.corebank_url,
            self.s.corebank_api_key,
            request.customer_id,
            transport=self._cb_transport,
        ) as cb:
            try:
                text, action = await self._act(cb, intent, fields)
            except CorebankError as e:
                text, action = self._explain_error(intent, e), None
        return BackendResponse(
            text=text,
            model=model,
            tokens_in=t_in,
            tokens_out=t_out,
            action=action,
            reason=reason,
            data={"fields": fields},
        )

    # ------------------------------------------------------------ actions
    async def _act(
        self, cb: CorebankClient, intent: str, f: dict[str, Any]
    ) -> tuple[str, dict | None]:
        if intent == "balance":
            accounts = await self._pick_accounts(cb, f["account_last4"])
            lines = []
            for a in accounts:
                bal = await cb.get(f"/v1/accounts/{a['account_no']}/balance")
                lines.append(
                    f"Your {_acct_label(a)} has a balance of {pkr(bal['balance'])}"
                    f" (available {pkr(bal['available_balance'])})."
                )
            return " ".join(lines) or "I couldn't find an account in your name.", None

        if intent in ("block_card", "unblock_card", "card_status"):
            cards = await cb.cards()
            card, ask = self._pick_card(cards, f["card_last4"], intent)
            if ask:
                return ask, None
            if intent == "card_status":
                status = card["status"]
                extra = f" ({card['blocked_reason']})" if card.get("blocked_reason") else ""
                return (
                    f"Your {_card_label(card)} is {status}{extra} and expires {card['expiry']}.",
                    None,
                )
            if intent == "block_card":
                _, otp = await cb.post(
                    f"/v1/cards/{card['id']}/block",
                    {"reason": f["block_reason"] or "customer_request"},
                )
            else:
                _, otp = await cb.post(f"/v1/cards/{card['id']}/unblock", {})
            verb = "block" if intent == "block_card" else "unblock"
            return (
                f"To {verb} your {_card_label(card)}, please enter the 6-digit code we sent "
                f"to {otp['sent_to']}. The code expires in 5 minutes.",
                _public_action(otp),
            )

        if intent == "transfer_status":
            if f["transfer_id"]:
                transfers = [await cb.get(f"/v1/transfers/{f['transfer_id']}")]
            else:
                transfers = await cb.transfers(limit=3)
            if not transfers:
                return "You have no recent transfers.", None
            lines = [
                f"{pkr(t['amount'])} to {t['beneficiary_name']} on {t['created_at'][:10]}: "
                f"{t['status']}" + (f" ({t['status_detail']})" if t.get("status_detail") else "")
                for t in transfers
            ]
            head = "Here is your transfer:" if len(lines) == 1 else "Your latest transfers:"
            return head + "\n" + "\n".join(f"- {line}" for line in lines), None

        if intent == "recent_transactions":
            accounts = await self._pick_accounts(cb, f["account_last4"])
            a = accounts[0]
            txs = await cb.get(f"/v1/accounts/{a['account_no']}/transactions", limit=5)
            if not txs:
                return f"There are no recent transactions on your {_acct_label(a)}.", None
            lines = [
                f"{t['ts'][:10]}  {t['description']}  "
                f"{'-' if t['amount'] < 0 else '+'}{pkr(abs(t['amount']))}"
                for t in txs
            ]
            return f"Last {len(txs)} transactions on your {_acct_label(a)}:\n" + "\n".join(
                f"- {line}" for line in lines
            ), None

        if intent == "transfer_money":
            missing = [
                label
                for key, label in (
                    ("amount", "the amount"),
                    ("to_iban", "the beneficiary's IBAN"),
                    ("beneficiary_name", "the beneficiary's name"),
                )
                if not f[key]
            ]
            if missing:
                return (
                    "I can help you send money. Please tell me "
                    + ", ".join(missing[:-1])
                    + (" and " if len(missing) > 1 else "")
                    + missing[-1]
                    + ".",
                    None,
                )
            accounts = await self._pick_accounts(cb, f["account_last4"])
            src = next((a for a in accounts if a["type"] == "current"), accounts[0])
            _, otp = await cb.post(
                "/v1/transfers",
                {
                    "from_account": src["account_no"],
                    "to_iban": f["to_iban"],
                    "beneficiary_name": f["beneficiary_name"],
                    "amount": f["amount"],
                },
            )
            return (
                f"To send {pkr(f['amount'])} from your {_acct_label(src)} to "
                f"{f['beneficiary_name']}, enter the 6-digit code sent to {otp['sent_to']}.",
                _public_action(otp),
            )

        return (
            "I can help with balances, recent transactions, card blocking and transfer "
            "status. Could you tell me a bit more about what you need?",
            None,
        )

    async def _pick_accounts(self, cb: CorebankClient, last4: str | None) -> list[dict]:
        accounts = await cb.accounts()
        if last4:
            match = [a for a in accounts if a["account_no"].endswith(last4)]
            if match:
                return match
        return accounts

    @staticmethod
    def _pick_card(cards: list[dict], last4: str | None, intent: str) -> tuple[dict, str | None]:
        if last4:
            match = [c for c in cards if c["last4"] == last4]
            if match:
                return match[0], None
            return {}, (
                f"I couldn't find a card ending {last4}. Your cards end in "
                + ", ".join(c["last4"] for c in cards)
                + ". Which one do you mean?"
            )
        if intent == "block_card":
            candidates = [c for c in cards if c["status"] == "active"]
        elif intent == "unblock_card":
            candidates = [c for c in cards if c["status"] == "blocked"]
        else:
            candidates = cards
        if len(candidates) == 1:
            return candidates[0], None
        if not candidates:
            state = "active" if intent == "block_card" else "blocked"
            return {}, f"You don't have any {state} cards right now."
        options = ", ".join(_card_label(c) for c in candidates)
        return {}, f"You have more than one card: {options}. Which one do you mean?"

    @staticmethod
    def _explain_error(intent: str, e: CorebankError) -> str:
        if e.status == 404:
            return "I couldn't find that in your accounts. Could you check the details?"
        if e.status == 409:
            return f"That can't be done right now: {e.detail}."
        if e.status == 422:
            return f"I couldn't start that: {e.detail}."
        log.error("corebank error on %s: %s", intent, e)
        raise BackendError(f"corebank error {e.status} on {intent}") from e
