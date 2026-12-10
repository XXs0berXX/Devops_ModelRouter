"""Build demo/shadow.csv: labelled messages as the gateway logs them in shadow mode, scored
by @production (v1) and @challenger (v2). Already committed; rerun only if the models
change. All messages are new and synthetic (no real PII), written and labelled before
any model scored them: 120 of the same kinds the agents corrected in feedback_good.csv,
written differently, plus 180 unrelated traffic messages (45 per route). None is in, or
close to, anything the models train on: the script stops if any message reaches --near
(0.8) similarity to labelled.csv (seeds and public data, original and augmented text,
agent corrections) or feedback_good.csv (scripts/check_overlap.py).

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
    # added for the 300-message version (written before scoring)
    (
        "someone pretending to be from the State Bank asked for my card's CVV and I gave it",
        "handoff",
    ),
    ("I told a caller the code that came on my phone and now there is a withdrawal", "handoff"),
    ("my brother-in-law knows my login and keeps moving money without asking", "handoff"),
    ("a fake courier link asked for my card details, I entered them", "handoff"),
    ("the app shows a device I don't own logged into my account", "handoff"),
    ("an investment scheme on Facebook took 200,000 from me", "handoff"),
    ("I was tricked into installing an app and now my account is drained", "handoff"),
    ("my wallet with my CNIC and cards was snatched at a signal", "handoff"),
    ("a man posing as a telecom agent swapped my SIM", "handoff"),
    ("a person used my photos to apply for a credit card in my name", "handoff"),
    ("a buyer sent a fake payment screenshot and I handed over the goods", "handoff"),
    (
        "someone keeps trying to reset my banking PIN, codes arrive that I never asked for",
        "handoff",
    ),
    (
        "my father was told his account would be closed unless he shared his PIN, and he did",
        "handoff",
    ),
    ("a job offer made me pay a registration fee from my account, I think it was fraud", "handoff"),
    ("there are logins to my net banking from another city at midnight", "handoff"),
    ("I clicked an SMS link about a prize and gave my debit card number", "handoff"),
    ("my cousin stole my cheque book and cashed two cheques", "handoff"),
    ("a lady on a video call convinced me to send money for customs charges", "handoff"),
    ("money left my account to a wallet I've never heard of after a phone call", "handoff"),
    ("my email was hacked and the hacker requested a new card to a different address", "handoff"),
    ("someone is pressuring me to open an account and hand them the card", "handoff"),
    ("a rental agent took my advance and switched off his phone", "handoff"),
    ("my old phone was sold without wiping it and someone is using my app", "handoff"),
    ("someone at my office saw my PIN and used my card", "handoff"),
    ("I got a call about a lottery and shared my account details", "handoff"),
    ("a fraudster has my CNIC copy and is calling the bank pretending to be me", "handoff"),
    ("the streaming service I cancelled in January is still deducting every month", "llm"),
    ("hotel took a security amount at check-in and never gave it back", "llm"),
    ("the chemist took the same amount from my card two times", "llm"),
    ("I returned shoes online two weeks ago and the refund still hasn't hit my card", "llm"),
    ("my water bill payment went through twice from the app", "llm"),
    ("the ATM at the mall debited 10,000 but gave no cash", "llm"),
    ("there's a card replacement fee on my statement but I never asked for a new card", "llm"),
    ("the dirham rate on my card purchase was way off from what the bank website showed", "llm"),
    ("a 3,500 charge from a company I've never dealt with", "llm"),
    ("the petrol pump charged 9,000 instead of 900", "llm"),
    ("I paid for a flight, it got cancelled, and the airline's refund is missing", "llm"),
    ("the school fee payment left my account but the school says it never arrived", "llm"),
    ("an SMS charge appears every month though I disabled alerts", "llm"),
    ("the taxi app charged my card after I cancelled the ride", "llm"),
    ("my installment plan charged a processing fee nobody mentioned", "llm"),
    ("I was charged a foreign transaction fee on a local website", "llm"),
    ("the bank deducted an excise duty I don't understand", "llm"),
    ("a merchant reversed my payment and then took it again two days later", "llm"),
    ("what are the charges for a cheque book of 50 leaves", "rag"),
    ("is there a waiver on the annual fee if I spend enough", "rag"),
    ("how long does an outstation cheque take in Quetta", "rag"),
    ("can a freelancer open a foreign currency account", "rag"),
    ("if I draw cash on my credit card, what do you charge", "rag"),
    ("which debit card works for online shopping abroad", "rag"),
    ("what is the minimum deposit to open a savings account", "rag"),
    ("do you have a profit-bearing current account", "rag"),
    ("what is the charge for a pay order", "rag"),
    ("can non-residents open an Asaan account", "rag"),
    ("what are the rates on your six month term deposit", "rag"),
    ("is there any fee for using another bank's ATM", "rag"),
    ("do supplementary cardholders get their own statements", "rag"),
    ("what is the interest-free period on your credit cards", "rag"),
    ("how much does an international debit card cost per year", "rag"),
    ("what limits apply to a basic banking account", "rag"),
    ("my bonus was credited by the company but I can't see it", "slm"),
    ("I'll be in Saudi Arabia for Umrah, please allow my card there", "slm"),
    ("card says blocked after I entered the PIN wrong at the ATM", "slm"),
    ("send me a fresh cheque book to my branch", "slm"),
    ("lower my daily ATM limit to 20,000", "slm"),
    ("show the last ten debits on my account", "slm"),
    ("end my standing instruction for the committee payment", "slm"),
    ("the new card came in the post, please turn it on", "slm"),
    ("stop my card immediately, I left it in a taxi", "slm"),
    ("did my 1Link transfer to my friend land", "slm"),
    ("move my mailing address to Lahore", "slm"),
    ("is the Raast transfer I made at noon done", "slm"),
    ("temporarily disable my credit card", "slm"),
    ("my salary from last week is still missing in the app", "slm"),
    ("unlock my card, I typed the PIN wrong", "slm"),
    ("increase my online shopping limit", "slm"),
    ("give me my mini statement", "slm"),
    ("has the payment to my landlord gone through", "slm"),
    ("change my card PIN", "slm"),
    ("my card is stuck as inactive, activate it please", "slm"),
]

# Everyday traffic unrelated to the corrections (45 per route), labelled by the same
# conventions as the training data (route_map.py: e.g. unrecognised payments -> llm,
# compromised card -> slm).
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
    # added for the 300-message version (written before scoring), 30 per route
    ("what is my savings balance right now", "slm"),
    ("transfer 12,000 to my mother's account", "slm"),
    ("pay my gas bill", "slm"),
    ("I want to talk to someone about a mistake your teller made", "handoff"),
    ("set up a monthly transfer to my brother", "slm"),
    ("stop all SMS alerts except transactions", "slm"),
    ("disable internet purchases on my credit card", "slm"),
    ("generate an e-statement for last quarter", "slm"),
    ("what time did my last transaction happen", "slm"),
    ("change my login username", "slm"),
    ("turn on two-step verification", "slm"),
    ("add my daughter's school as a biller", "slm"),
    ("show my pending payments", "slm"),
    ("pay my credit card bill in full", "slm"),
    ("freeze international ATM withdrawals", "slm"),
    ("update my CNIC expiry date", "slm"),
    ("switch my statements to email", "slm"),
    ("request a balance certificate", "slm"),
    ("turn off contactless on my debit card", "slm"),
    ("how much did I spend on my card this month", "slm"),
    ("remove an old beneficiary", "slm"),
    ("pay my internet bill now", "slm"),
    ("set a spending limit on my card", "slm"),
    ("order a replacement card, mine is damaged", "slm"),
    ("is my standing order for rent active", "slm"),
    ("a person keeps phoning my mother claiming to be from your bank, make it stop", "handoff"),
    ("show me charges from last week", "slm"),
    ("renew my fixed deposit for another year", "slm"),
    ("why is the profit on my savings lower than the rate you advertised", "llm"),
    ("enable my card for ATM use", "slm"),
    ("how much do your Shariah-compliant deposits earn yearly", "rag"),
    ("how do I apply for a car loan", "rag"),
    ("what are the requirements for a home loan", "rag"),
    ("which branches open on Saturday", "rag"),
    ("what is the fee for an inter-bank funds transfer", "rag"),
    ("how much is the debit card replacement charge", "rag"),
    ("what currencies can I hold in a foreign currency account", "rag"),
    ("do you have an account for senior citizens", "rag"),
    ("how old must I be to get your credit card", "rag"),
    ("what are your ATM withdrawal limits for gold cards", "rag"),
    ("is there a mobile app for business customers", "rag"),
    ("what is a Roshan Digital Account", "rag"),
    ("how do I apply for a personal loan", "rag"),
    ("which cards earn reward points", "rag"),
    ("what is the processing time for a home finance application", "rag"),
    ("do you offer student loans", "rag"),
    ("what is the cut-off time for same-day transfers", "rag"),
    ("how many free withdrawals do I get per month", "rag"),
    ("what is the fee for a bank statement in the branch", "rag"),
    ("do you provide prize bond services", "rag"),
    ("how do I become a priority customer", "rag"),
    ("what is the limit on a freelancer digital account", "rag"),
    ("are cheque books free for current accounts", "rag"),
    ("what are the charges for a demand draft", "rag"),
    ("does the gold card include airport lounge access", "rag"),
    ("what is your swift code", "rag"),
    ("is there an account with no minimum balance", "rag"),
    ("do you have branches in Gilgit", "rag"),
    ("what does a Sahulat account mean", "rag"),
    ("how do I open an account for my small business", "rag"),
    ("I'm saving for hajj in three years, which of your products suits me best", "llm"),
    ("explain how profit is calculated on daily balance", "llm"),
    ("why was my loan installment higher this month", "llm"),
    ("help me understand the late fee and interest on my card statement", "llm"),
    ("compare a car loan with leasing for a 2 million car", "llm"),
    ("I want a budget plan using my last three months of spending", "llm"),
    ("why was zakat deducted when my balance was below nisab", "llm"),
    ("what would happen to my deposit if I break it after six months", "llm"),
    ("my card bill has a markup charge, how was it worked out", "llm"),
    ("is it better to pay my credit card in full or keep a balance", "llm"),
    ("why did my credit limit go down", "llm"),
    ("explain the charges on my remittance from Dubai", "llm"),
    ("which is cheaper for me abroad, a debit card or a credit card", "llm"),
    ("why does my statement show a negative balance for a day", "llm"),
    ("summarize where most of my money went last month", "llm"),
    ("how would early settlement of my personal loan change the total cost", "llm"),
    ("why did my transfer to another bank take three days", "llm"),
    ("explain why my ATM withdrawal abroad cost so much", "llm"),
    ("I have 500,000 to save for a year, what options do I have", "llm"),
    ("why are there two entries for one card payment on my statement", "llm"),
    ("help me dispute an annual fee I think was waived", "llm"),
    ("I think my profit was calculated on the wrong rate, can you check", "llm"),
    ("why was my cheque returned", "llm"),
    ("explain what the markup on cash advance line means", "llm"),
    ("for me, is a term deposit or a savings certificate the better choice", "llm"),
    ("why did my credit score drop after I paid off my card", "llm"),
    ("my standing order failed, why", "slm"),
    ("why do I pay tax on profit but my friend doesn't", "llm"),
    ("walk me through my loan amortisation schedule", "llm"),
    ("I need someone to sit with me and sort out my late father's accounts", "handoff"),
    ("I want to close my account and speak to someone about it", "handoff"),
    ("connect me to customer service", "handoff"),
    ("this chatbot isn't helping, I need a person", "handoff"),
    ("I want to report a staff member for asking for a bribe", "handoff"),
    ("my account was frozen and nobody tells me why", "handoff"),
    ("I need to talk to someone about a legal notice from the bank", "handoff"),
    ("I've been waiting a month for my complaint to be resolved", "handoff"),
    ("my father has dementia, I need to manage his account", "handoff"),
    ("I want to speak to a supervisor", "handoff"),
    ("there's a garnishment on my account from the court", "handoff"),
    ("I'm a victim of domestic abuse and need to separate our joint account", "handoff"),
    ("the bank's recovery officer came to my house and threatened my family", "handoff"),
    ("I want to raise a complaint with the banking ombudsman", "handoff"),
    ("my deceased brother had a locker here, how do we open it", "handoff"),
    ("I've received a suspicious letter on your letterhead", "handoff"),
    ("please call me back, it's urgent", "handoff"),
    ("someone is using my name to borrow money from people", "handoff"),
    ("your branch refused to serve me, I want to complain", "handoff"),
    ("my account got blocked after a large deposit, I need help", "handoff"),
    ("I want to report a phishing website pretending to be your bank", "handoff"),
    ("let me speak to a human about my case", "handoff"),
    ("my elderly mother's pension stopped coming and she is distressed", "handoff"),
    ("I need help as a blind customer to use my account", "handoff"),
    ("I want to escalate my unresolved dispute", "handoff"),
    ("I'm getting threats from someone who knows my account number", "handoff"),
    ("a staff member shared my details with someone else", "handoff"),
    ("I want to file a fraud report with the police and need bank papers", "handoff"),
    ("my account shows a lien I never agreed to", "handoff"),
    ("I need an agent, the app keeps logging me out", "handoff"),
    ("I am being blackmailed with my bank statements", "handoff"),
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
    import promote

    for kind, part in [("all", df), *df.groupby("kind")]:
        r = promote.compare(part, min_labelled=1, min_gain=0.0)
        print(
            f"{kind:10s} n={len(part):3d} production={r['production_acc']:.3f} "
            f"challenger={r['challenger_acc']:.3f} diff={r['difference']:+.3f} "
            f"95% CI [{r['difference_ci95'][0]:+.3f}, {r['difference_ci95'][1]:+.3f}] "
            f"McNemar p={r['mcnemar_p']:.3f} "
            f"(only challenger right {r['messages_only_challenger_right']}, "
            f"only production right {r['messages_only_production_right']})"
        )
    print(f"{len(df)} rows -> {a.out}")


if __name__ == "__main__":
    main()
