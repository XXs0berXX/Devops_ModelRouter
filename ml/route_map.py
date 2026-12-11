"""Banking77 intent -> ModelRoute route.

slm     : an action or status lookup on the customer's own card/account (mock core-banking API)
rag     : a general question answered from product terms / schedule of charges
llm     : a complaint (money missing, unknown charge, refund dispute) -> masked cloud triage
handoff : high-risk or needs a human (closing account, failed KYC)

Review this table as a team: it is the single biggest design choice in the dataset.
"""

BANKING77_ROUTE_MAP = {
    # ---- SLM: actions and status on the customer's own card/account
    "activate_my_card": "slm",
    "card_arrival": "slm",
    "card_delivery_estimate": "slm",
    "card_linking": "slm",
    "card_not_working": "slm",
    "change_pin": "slm",
    "compromised_card": "slm",
    "contactless_not_working": "slm",
    "declined_card_payment": "slm",
    "declined_cash_withdrawal": "slm",
    "declined_transfer": "slm",
    "edit_personal_details": "slm",
    "failed_transfer": "slm",
    "get_disposable_virtual_card": "slm",
    "get_physical_card": "slm",
    "getting_spare_card": "slm",
    "getting_virtual_card": "slm",
    "lost_or_stolen_card": "slm",
    "lost_or_stolen_phone": "slm",
    "order_physical_card": "slm",
    "passcode_forgotten": "slm",
    "pending_card_payment": "slm",
    "pending_cash_withdrawal": "slm",
    "pending_top_up": "slm",
    "pending_transfer": "slm",
    "pin_blocked": "slm",
    "top_up_failed": "slm",
    "transfer_not_received_by_recipient": "slm",
    "balance_not_updated_after_bank_transfer": "slm",
    "balance_not_updated_after_cheque_or_cash_deposit": "slm",
    "cancel_transfer": "slm",
    "beneficiary_not_allowed": "slm",
    "virtual_card_not_working": "slm",
    # ---- RAG: product / fee / policy questions
    "age_limit": "rag",
    "apple_pay_or_google_pay": "rag",
    "atm_support": "rag",
    "automatic_top_up": "rag",
    "card_about_to_expire": "rag",
    "card_acceptance": "rag",
    "country_support": "rag",
    "disposable_card_limits": "rag",
    "exchange_charge": "rag",
    "exchange_rate": "rag",
    "exchange_via_app": "rag",
    "fiat_currency_support": "rag",
    "receiving_money": "rag",
    "supported_cards_and_currencies": "rag",
    "top_up_by_bank_transfer_charge": "rag",
    "top_up_by_card_charge": "rag",
    "top_up_by_cash_or_cheque": "rag",
    "top_up_limits": "rag",
    "topping_up_by_card": "rag",
    "transfer_into_account": "rag",
    "transfer_timing": "rag",
    "verify_my_identity": "rag",
    "verify_source_of_funds": "rag",
    "verify_top_up": "rag",
    "visa_or_mastercard": "rag",
    "why_verify_identity": "rag",
    # ---- LLM: complaints and disputes
    "card_payment_fee_charged": "llm",
    "card_payment_not_recognised": "llm",
    "card_payment_wrong_exchange_rate": "llm",
    "card_swallowed": "llm",
    "cash_withdrawal_charge": "llm",
    "cash_withdrawal_not_recognised": "llm",
    "direct_debit_payment_not_recognised": "llm",
    "extra_charge_on_statement": "llm",
    "Refund_not_showing_up": "llm",
    "request_refund": "llm",
    "reverted_card_payment?": "llm",
    "top_up_reverted": "llm",
    "transaction_charged_twice": "llm",
    "transfer_fee_charged": "llm",
    "wrong_amount_of_cash_received": "llm",
    "wrong_exchange_rate_for_cash_withdrawal": "llm",
    # ---- HANDOFF: high risk, a human should own it
    "terminate_account": "handoff",
    "unable_to_verify_identity": "handoff",
}

assert len(BANKING77_ROUTE_MAP) == 77, len(BANKING77_ROUTE_MAP)

# CLINC150 ("plus" config): only the banking / credit-card intents that map cleanly.
# Left out on purpose: bill_balance, bill_due, pay_bill (utility bills), routing (US routing
# numbers), credit_score, improve_credit_score, min_payment, expiration_date (Banking77 puts
# card expiry under rag, CLINC means "when does MY card expire"), direct_deposit.
# Also left out: freeze_account. As slm it contradicted the handoff seeds (closure_freeze:
# "freeze my entire account" -> handoff); as handoff its rows ("put a block on my <bank>
# account", none mention a card) pulled "please block my debit card" towards handoff.
# The handoff seeds already cover whole-account freezes; card blocks stay slm (Banking77,
# Bitext block_card).
# Out-of-scope queries ("oos") go to handoff: the bot cannot act on them.
CLINC150_ROUTE_MAP = {
    # slm: actions and lookups on the customer's own account/card
    "report_lost_card": "slm",
    "pin_change": "slm",
    "card_declined": "slm",
    "transfer": "slm",
    "balance": "slm",
    "transactions": "slm",
    "spending_history": "slm",
    "new_card": "slm",
    "damaged_card": "slm",
    "replacement_card_duration": "slm",
    "order_checks": "slm",
    "application_status": "slm",
    "credit_limit_change": "slm",
    # rag: product terms and rates
    "interest_rate": "rag",
    "apr": "rag",
    "international_fees": "rag",
    "redeem_rewards": "rag",
    "exchange_rate": "rag",
    # handoff: fraud, blocked account, out of scope
    "report_fraud": "handoff",
    "account_blocked": "handoff",
    "oos": "handoff",
}

# Bitext retail banking: loan, mortgage, password, find_* and create_account are left out.
BITEXT_ROUTE_MAP = {
    "human_agent": "handoff",
    "customer_service": "handoff",
    "close_account": "handoff",
    "dispute_ATM_withdrawal": "llm",
    "recover_swallowed_card": "llm",
    "check_fees": "rag",
    "check_card_annual_fee": "rag",
    "activate_card": "slm",
    "activate_card_international_usage": "slm",
    "block_card": "slm",
    "cancel_card": "slm",
    "check_current_balance_on_card": "slm",
    "check_recent_transactions": "slm",
    "make_transfer": "slm",
    "cancel_transfer": "slm",
}
