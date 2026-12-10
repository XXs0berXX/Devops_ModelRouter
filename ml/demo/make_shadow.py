"""Build demo/shadow.csv: labelled messages as the gateway logs them in shadow mode, scored
by @production (v1) and @challenger (v2). Already committed; rerun only if the models
change. All messages are new and synthetic (no real PII): 40 of the same kinds the
agents corrected in feedback_good.csv, written differently, plus 60 unrelated traffic
messages. None is in, or close to, anything the models train on: the script stops if
any message reaches --near (0.8) similarity to labelled.csv (seeds and public data,
original and augmented text, agent corrections) or feedback_good.csv
(scripts/check_overlap.py).

Usage (from ml/, MLFLOW_TRACKING_URI + ML_STATE_DIR set, after demo step 3):
  python demo/make_shadow.py demo/shadow.csv
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # ml/
sys.path.insert(0, str(HERE.parent / "scripts"))

import pandas as pd  # noqa: E402
from check_overlap import corpus, max_similarity  # noqa: E402
from common import normalize  # noqa: E402

# Same kinds as the agent corrections in feedback_good.csv, worded independently.
CORRECTED_KINDS = [
    ("a woman phoned saying she was from head office and I read her the six digit code", "handoff"),
    ("after a call from so-called customer care my savings vanished", "handoff"),
    ("I cannot log in anymore and the email on my profile was swapped without me", "handoff"),
    ("a stranger on WhatsApp got me to approve a request and Rs 80,000 is missing", "handoff"),
    ("my SIM went dead and right after that transfers started leaving my account", "handoff"),
    ("I bought a phone from an Instagram page, paid upfront, nothing ever came", "handoff"),
    ("a man keeps extorting weekly payments out of me", "handoff"),
    ("my late mother's account still receives payments, what should we do", "handoff"),
    ("there is a personal loan in my name that I never applied for", "handoff"),
    ("the police want a letter from the bank about the theft", "handoff"),
    ("my laptop got hacked and someone used my internet banking", "handoff"),
    ("I gave remote access of my phone to a fake bank technician", "handoff"),
    ("my gym membership ended in March yet they billed my card again in May", "llm"),
    ("the car rental firm is still holding 50,000 on my card three weeks later", "llm"),
    ("dinner bill was 4,200 but 6,200 got deducted", "llm"),
    ("the online shop accepted my return yet the money is not back on the card", "llm"),
    ("my internet bill got paid two times this month, can one be reversed", "llm"),
    ("withdrew 20,000 from the machine but only 15,000 came out", "llm"),
    ("there's an annual maintenance charge nobody told me about", "llm"),
    ("I was charged a conversion rate far above the market rate in Bangkok", "llm"),
    ("a charge from an app store that I know nothing about", "llm"),
    ("how many working days does an inter-city cheque take", "rag"),
    ("can overseas Pakistanis open a Roshan Digital account with you", "rag"),
    ("how much do you charge when the credit card bill is paid late", "rag"),
    ("which of your cards are lifetime free", "rag"),
    ("are there charges for swiping my debit card in Europe", "rag"),
    ("how much must sit in a current account to avoid charges", "rag"),
    ("what return do your one year term deposits give", "rag"),
    ("can my son get an add-on card on my account", "rag"),
    ("my pay for this month isn't showing yet", "slm"),
    ("I'm travelling to Turkey next week, note it on my card", "slm"),
    ("typed the wrong PIN three times and now the card won't work", "slm"),
    ("order me a 25 leaf cheque book", "slm"),
    ("set my IBFT limit to 200,000", "slm"),
    ("list today's transactions", "slm"),
    ("stop the standing order for my car installment", "slm"),
    ("my replacement card arrived, switch it on", "slm"),
    ("freeze my card right now, I lost my bag", "slm"),
    ("did the Raast payment to my sister go through", "slm"),
    ("connect me with a human please", "handoff"),
]

# Everyday traffic unrelated to the corrections, labelled by the same conventions as the
# training data (route_map.py: e.g. unrecognised payments -> llm, compromised card -> slm).
UNRELATED = [
    ("tell me the money left in my current account", "slm"),
    ("send 5,000 to my saved beneficiary", "slm"),
    ("pay my electricity bill from savings", "slm"),
    ("change my registered mobile number", "slm"),
    ("download my statement for October", "slm"),
    ("turn off international transactions on my card", "slm"),
    ("reset my mobile banking password", "slm"),
    ("when is my credit card due date", "slm"),
    ("top up my phone with 500 rupees", "slm"),
    ("add a new beneficiary for interbank transfer", "slm"),
    ("how much limit is left on my credit card", "slm"),
    ("enable online shopping on my debit card", "slm"),
    ("update my email address", "slm"),
    ("has Monday's cheque deposit cleared", "slm"),
    ("cancel the transfer I scheduled for Friday", "slm"),
    ("what documents do I need to open a savings account", "rag"),
    ("do you have an Islamic home finance product", "rag"),
    ("what are your branch timings during Ramadan", "rag"),
    ("how much profit does your basic savings account pay", "rag"),
    ("is there a fee for SMS alerts", "rag"),
    ("how does your car financing work", "rag"),
    ("can a student open an account without a salary slip", "rag"),
    ("what is the most I can send through IBFT in a day", "rag"),
    ("do you offer locker facilities", "rag"),
    ("which papers are needed for a business account", "rag"),
    ("what is the age limit for a junior account", "rag"),
    ("do you charge for a duplicate statement", "rag"),
    ("how long does a new debit card take to arrive", "slm"),
    ("is zakat deducted automatically from savings accounts", "rag"),
    ("what insurance comes with the platinum card", "rag"),
    ("compare your savings account with a term deposit for saving over two years", "llm"),
    ("explain why my credit card interest is higher this month", "llm"),
    ("I want to understand how the minimum payment on my card is calculated", "llm"),
    ("help me plan how to pay off my credit card balance in six months", "llm"),
    ("why did my account get debited for tax on cash withdrawal", "llm"),
    ("my statement shows a reversal and then the same charge again, what happened", "llm"),
    ("explain the difference between IBFT and Raast for large payments", "llm"),
    ("I was charged withholding tax on profit, how is that worked out", "llm"),
    ("why is my available balance lower than my ledger balance", "llm"),
    ("which costs me less for sending money to the UK, a wire or a card payment", "llm"),
    ("break down the fees on my last international transfer", "llm"),
    ("a merchant took a pre-authorisation and then charged a different amount", "llm"),
    ("my profit payout was smaller than last quarter, why", "llm"),
    ("walk me through what happens if I miss two loan installments", "rag"),
    ("I disagree with a charge on my statement and want to dispute it", "llm"),
    ("I want to file a formal complaint about your branch staff", "handoff"),
    ("put me through to a real person", "handoff"),
    ("my spouse died last month, can I get to the funds he left with you", "handoff"),
    ("I think someone filmed me at the ATM and copied my card", "slm"),
    ("I've been threatened by a recovery agent from your bank", "handoff"),
    ("there is a court order about my account, who handles that", "handoff"),
    ("I got an email from you asking for my password, is it real", "handoff"),
    ("your agent was rude to me, I want to escalate", "handoff"),
    ("someone withdrew cash with my card while I was asleep", "llm"),
    ("I want to speak to the branch manager about my case", "handoff"),
    ("an unknown person used my CNIC to open an account", "handoff"),
    ("I keep getting calls asking for my card number, I feel harassed", "handoff"),
    ("I need help, my account was emptied overnight", "handoff"),
    ("I'm not satisfied with the bot, give me a human", "handoff"),
    ("my business account was used for a payment I didn't authorise", "llm"),
]


def messages() -> pd.DataFrame:
    df = pd.DataFrame(CORRECTED_KINDS + UNRELATED, columns=["text", "label"])
    df["kind"] = ["corrected"] * len(CORRECTED_KINDS) + ["unrelated"] * len(UNRELATED)
    assert not df["text"].map(normalize).duplicated().any()
    return df


def overlap(df: pd.DataFrame, extra: list[str]) -> pd.Series:
    """Max similarity of each message to the training texts (check_overlap.py)."""
    train = corpus(extra)
    keys = {normalize(t) for t in train}
    sim, _ = max_similarity(list(df["text"]), train)
    sim[df["text"].map(normalize).isin(keys).to_numpy()] = 1.0
    return pd.Series(sim, index=df.index)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--near", type=float, default=0.8)
    a = ap.parse_args(argv)
    import mlflow.sklearn

    df = messages()
    sim = overlap(df, [str(HERE / "feedback_good.csv")])
    close = sim >= a.near
    if close.any():  # (assign() on an empty frame would adopt sim's index)
        too_close = df[close].assign(similarity=sim[close].round(3))
        sys.exit(f"too close to training data:\n{too_close.to_string()}")
    print(f"max similarity to training data: {sim.max():.3f} (median {sim.median():.3f})")
    prod = mlflow.sklearn.load_model("models:/modelroute-router@production")
    chal = mlflow.sklearn.load_model("models:/modelroute-router@challenger")
    df["production_route"] = prod.predict(df["text"])
    df["challenger_route"] = chal.predict(df["text"])
    df[["text", "production_route", "challenger_route", "label"]].to_csv(a.out, index=False)
    for who in ("production", "challenger"):
        right = df[f"{who}_route"] == df["label"]
        by_kind = right.groupby(df["kind"]).mean().round(3).to_dict()
        print(f"{who:10s} accuracy all={right.mean():.3f} {by_kind}")
    print(f"{len(df)} rows -> {a.out}")


if __name__ == "__main__":
    main()
