"""Build demo/feedback_good.csv and feedback_bad.csv with v1's predictions (already
committed; rerun only if the base data changes). Synthetic messages, no real PII.

Usage (from ml/, ML_STATE_DIR = the demo state, after demo step 1):
  python demo/make_feedback.py demo
"""

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ml/

import model_io  # noqa: E402
import pandas as pd  # noqa: E402
from common import MODELS  # noqa: E402

GOOD = [  # (text, correct route): agent corrections
    ("someone called pretending to be the bank and I gave them my OTP", "handoff"),
    (
        "a person claiming to be from your security team made me read out the code from my sms",
        "handoff",
    ),
    ("money keeps leaving my account and it is not me doing it", "handoff"),
    ("my online banking login was changed by someone else and transfers are going out", "handoff"),
    (
        "I think I have been scammed, I sent money to a fake seller and now they have blocked me",
        "handoff",
    ),
    ("someone is using my account right now, I can see transfers happening", "handoff"),
    ("a fraudster talked me into approving a payment request in the app", "handoff"),
    ("my phone was stolen and the thief is sending money from my banking app", "handoff"),
    ("I need to report identity theft, someone opened an account with my details", "handoff"),
    ("my elderly father gave his card PIN to a caller who said he was from the bank", "handoff"),
    (
        "got a call about a refund and they asked me to share the verification code, I did",
        "handoff",
    ),
    ("the merchant refunded me last week but my balance still shows the old amount", "llm"),
    (
        "I paid my electricity bill twice by mistake through the app, please return one payment",
        "llm",
    ),
    ("a subscription I cancelled months ago is still taking money from my card", "llm"),
    ("the exchange rate on my card payment in Dubai was much worse than advertised", "llm"),
    ("the cash machine counted out less money than the receipt says", "llm"),
    ("why is there a 1,000 rupee charge called service fee on my statement", "llm"),
    ("do you offer a credit card with no annual fee", "rag"),
    ("what is your clearing time for outstation cheques", "rag"),
    ("is there any charge for using my debit card abroad", "rag"),
    ("what is the minimum balance for a current account", "rag"),
    ("can I open a dollar account as a freelancer", "rag"),
    ("please send me a new cheque book", "slm"),
    ("increase my daily transfer limit", "slm"),
    ("my new card still shows as not activated, please activate it", "slm"),
    ("I want to update the address on my account", "slm"),
    ("has the money I sent through Raast this morning reached", "slm"),
    ("my card got locked after too many PIN attempts at the shop", "slm"),
    ("stop my card, I left it at a shop", "slm"),
    ("show me my last five transactions", "slm"),
    ("cancel the standing order I set up for rent", "slm"),
    # harder cases
    ("my late mother's account still receives her pension every month", "handoff"),
    ("a man on the phone knew my account number and moved my savings elsewhere", "handoff"),
    ("I want to file an FIR about the transactions on my account, please help", "handoff"),
    ("my account shows a loan I never applied for", "handoff"),
    ("someone is blackmailing me into sending them money", "handoff"),
    ("the shopkeeper charged my card 5,000 but my bill was only 500", "llm"),
    ("the hotel kept a deposit on my card even after I checked out", "llm"),
    ("I returned the shoes but the store's money never came back to my card", "llm"),
    ("my salary is not showing in my balance yet", "slm"),
    ("put a travel notice on my card for Turkey", "slm"),
    ("can a non resident open an account online", "rag"),
    ("what happens if I miss my credit card payment", "rag"),
]
N_CORRECTIONS = 32  # every message v1 gets wrong, then right ones in list order
THUMBS_UP = [
    "please block my credit card",
    "what is the profit rate on a savings account",
    "I was charged twice for one purchase",
    "I want to talk to a person",
    "has my transfer gone through",
]
THUMBS_DOWN = ["it is about the thing I asked before"]

# Wrong labels on purpose (REJECT path): clear messages, systematically mislabelled.
BAD_TEMPLATES = {
    "rag": [  # really slm
        "block my {c} card now",
        "freeze my {c} card please",
        "change the pin of my {c} card",
        "activate my {c} card",
        "my {c} card is lost, stop it",
        "send me a replacement {c} card",
    ],
    "handoff": [  # really rag
        "what is the annual fee on the {c} card",
        "what are the charges for the {c} card",
        "how much is the issuance fee of the {c} card",
        "what is the withdrawal limit of the {c} card",
    ],
    "slm": [  # really llm
        "I was charged twice on my {c} card",
        "there is a payment on my {c} card I do not know",
        "my refund on the {c} card has not come",
        "wrong amount was taken from my {c} card",
    ],
}
CARDS = ["debit", "credit", "gold", "visa", "mastercard", "platinum", "classic", "virtual"]


def predict(m, texts):
    proba = m.predict_proba(texts)
    return [m.classes[i] for i in proba.argmax(1)], proba.max(1).round(4)


def frame(rows, m, start):
    df = pd.DataFrame(rows, columns=["text", "corrected_route", "thumbs"])
    df["predicted_route"], df["confidence"] = predict(m, list(df["text"]))
    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC) + timedelta(days=start)
    df["created_at"] = [(t0 + timedelta(minutes=17 * i)).isoformat() for i in range(len(df))]
    return df[["created_at", "text", "predicted_route", "confidence", "corrected_route", "thumbs"]]


def main(out: Path) -> None:
    m = model_io.load(str(MODELS / "router"))
    pred, _ = predict(m, [t for t, _ in GOOD])
    wrong = [g for g, p in zip(GOOD, pred, strict=True) if p != g[1]]
    right = [g for g, p in zip(GOOD, pred, strict=True) if p == g[1]]
    chosen = set(wrong + right[: max(0, N_CORRECTIONS - len(wrong))])
    good = (
        [(t, r, None) for t, r in GOOD if (t, r) in chosen]
        + [(t, None, "up") for t in THUMBS_UP]
        + [(t, None, "down") for t in THUMBS_DOWN]
    )
    g = frame(good, m, 0)
    bad = [
        (tpl.format(c=c), r, None)
        for r, tpls in BAD_TEMPLATES.items()
        for tpl in tpls
        for c in CARDS
    ]
    b = frame(bad, m, 5)
    out.mkdir(parents=True, exist_ok=True)
    g.to_csv(out / "feedback_good.csv", index=False)
    b.to_csv(out / "feedback_bad.csv", index=False)
    c = g[g["corrected_route"].notna()]
    n_wrong = int((c.predicted_route != c.corrected_route).sum())
    print(f"good: {len(g)} rows, {len(c)} corrections, v1 wrong on {n_wrong}")
    print(
        c[c.predicted_route != c.corrected_route][
            ["text", "predicted_route", "corrected_route"]
        ].to_string()
    )
    print(f"bad: {len(b)} rows")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
