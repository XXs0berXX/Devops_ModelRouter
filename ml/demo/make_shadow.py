"""Build demo/shadow.csv: labelled messages as the gateway logs them in shadow mode, scored
by @production (v1) and @challenger (v2). Already committed; rerun only if the models
change. 40 new synthetic messages + 70 from the test split (no real PII).

Usage (from ml/, MLFLOW_TRACKING_URI + ML_STATE_DIR set, after demo step 3):
  python demo/make_shadow.py demo/shadow.csv
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # ml/

import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402
from common import PROCESSED  # noqa: E402

NEW = [
    ("a caller said he was from the bank and I told him the one time password", "handoff"),
    ("I shared the code from my text message with a man who said he was a bank officer", "handoff"),
    ("transfers I never made keep appearing, someone else has control of my account", "handoff"),
    ("somebody changed my app password and is sending money out", "handoff"),
    ("I was conned into approving a payment on my phone", "handoff"),
    ("my stolen phone is being used to transfer money from my account", "handoff"),
    ("I paid a fake online seller and he disappeared with the money", "handoff"),
    ("someone threatened me into making transfers", "handoff"),
    ("my deceased father's account is still getting his pension", "handoff"),
    ("a loan is showing on my account that I never took", "handoff"),
    ("I need to file a police report about my account", "handoff"),
    ("the man on the phone knew my details and emptied my savings", "handoff"),
    ("I cancelled a subscription but it is still charging my card", "llm"),
    ("the hotel did not release the deposit from my card after checkout", "llm"),
    ("the shop charged far more than what my receipt says", "llm"),
    ("a refund from the store never reached my card", "llm"),
    ("I was billed twice for the same utility payment, return one", "llm"),
    ("the receipt says one amount but the ATM gave me less", "llm"),
    ("what is this service charge on my statement, I never agreed to it", "llm"),
    ("the rate on my foreign card payment was worse than the one advertised", "llm"),
    ("what is the cheque clearing time for other cities", "rag"),
    ("can people living abroad open an account online", "rag"),
    ("what is the penalty if I pay my credit card bill late", "rag"),
    ("is there a credit card without yearly fees", "rag"),
    ("what fee do you charge for card use outside Pakistan", "rag"),
    ("minimum balance needed for a current account?", "rag"),
    ("my salary has not appeared in my balance", "slm"),
    ("add a travel notice for my trip to Malaysia", "slm"),
    ("my card is locked after wrong PIN tries", "slm"),
    ("please issue a new cheque book", "slm"),
    ("raise my daily transfer limit", "slm"),
    ("show my recent transactions", "slm"),
    ("cancel my monthly rent standing order", "slm"),
    ("activate the card that came today", "slm"),
    ("block my card, my wallet was stolen", "slm"),
    ("what is the profit rate on term deposits", "rag"),
    ("there is a card payment I don't recognise", "llm"),
    ("I want to talk to an agent", "handoff"),
    ("is my IBFT to my brother complete", "slm"),
    ("how do I get a supplementary card for my wife", "rag"),
]


def main(out: str) -> None:
    test = pd.read_csv(PROCESSED / "test.csv")
    routine = test.groupby("route").sample(n=18, random_state=42)[["text", "route"]].head(70)
    df = pd.concat([pd.DataFrame(NEW, columns=["text", "route"]), routine], ignore_index=True)
    prod = mlflow.sklearn.load_model("models:/modelroute-router@production")
    chal = mlflow.sklearn.load_model("models:/modelroute-router@challenger")
    df["production_route"] = prod.predict(df["text"])
    df["challenger_route"] = chal.predict(df["text"])
    df = df.rename(columns={"route": "label"})[
        ["text", "production_route", "challenger_route", "label"]
    ]
    df.to_csv(out, index=False)
    for who in ("production", "challenger"):
        acc_all = (df[f"{who}_route"] == df["label"]).mean()
        acc_new = (df[f"{who}_route"][: len(NEW)] == df["label"][: len(NEW)]).mean()
        print(f"{who:10s} accuracy all={acc_all:.3f} new={acc_new:.3f}")
    print(f"{len(df)} rows -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
