"""Request and response models (they also drive the OpenAPI docs at /docs)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Customer(BaseModel):
    id: str
    full_name: str
    cnic: str
    phone: str
    email: str
    date_of_birth: str
    address: str
    city: str
    kyc_status: str


class Account(BaseModel):
    account_no: str
    iban: str
    customer_id: str
    type: str
    currency: str
    balance: float
    status: str
    branch_code: str


class Balance(BaseModel):
    account_no: str
    currency: str
    balance: float
    available_balance: float
    as_of: str


class Card(BaseModel):
    id: str
    account_no: str
    masked_pan: str
    last4: str
    network: str
    status: str
    expiry: str
    blocked_reason: str | None = None
    blocked_at: str | None = None


class Transaction(BaseModel):
    id: int
    ts: str
    description: str
    channel: str
    amount: float
    balance_after: float
    status: str
    reference: str


class Transfer(BaseModel):
    id: str
    from_account: str
    to_iban: str
    beneficiary_name: str
    amount: float
    status: str
    status_detail: str | None
    created_at: str
    updated_at: str


class Dispute(BaseModel):
    id: str
    customer_id: str
    account_no: str | None
    transaction_id: int | None
    category: str
    description: str
    status: str
    created_at: str


class BlockCardRequest(BaseModel):
    reason: Literal["lost", "stolen", "damaged", "suspicious_activity", "customer_request"] = (
        "customer_request"
    )


class TransferRequest(BaseModel):
    from_account: str = Field(min_length=14, max_length=14)
    to_iban: str = Field(min_length=24, max_length=34)
    beneficiary_name: str = Field(min_length=2, max_length=80)
    amount: float = Field(gt=0, le=10_000_000)


class AddressUpdateRequest(BaseModel):
    address: str = Field(min_length=5, max_length=200)
    city: str = Field(min_length=2, max_length=50)


class DisputeRequest(BaseModel):
    customer_id: str
    account_no: str | None = None
    transaction_id: int | None = None
    category: Literal[
        "atm_cash_not_dispensed",
        "unauthorized_transaction",
        "card_issue",
        "transfer_issue",
        "service",
        "other",
    ]
    description: str = Field(min_length=5, max_length=2000)


class OTPRequired(BaseModel):
    """Returned (HTTP 202) when an action needs OTP confirmation."""

    status: Literal["otp_required"] = "otp_required"
    challenge_id: str
    action: str
    sent_to: str
    expires_at: str
    message: str
    demo_code: str | None = Field(
        default=None, description="Only present when COREBANK_DEMO_MODE is on"
    )


class OTPVerifyRequest(BaseModel):
    code: str = Field(pattern=r"^\s*\d{6}\s*$")


class ActionResult(BaseModel):
    status: Literal["completed"] = "completed"
    action: str
    message: str
    data: dict


class SMS(BaseModel):
    phone: str
    message: str
    created_at: str


class Health(BaseModel):
    status: str
    version: str
    customers: int
