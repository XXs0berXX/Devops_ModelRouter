"""Unit tests for ml/ and router/: route map, generators, tau, PII masking, gate,
retrain labels, promotion, router.predict() contract. Offline: no download, no MLflow."""

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml"))

from common import ROUTES, SEEDS  # noqa: E402
from feedback_io import mask_pii  # noqa: E402
from metrics import choose_tau, evaluate  # noqa: E402
from route_map import BANKING77_ROUTE_MAP  # noqa: E402


def test_route_map_covers_77_intents_with_valid_routes():
    assert len(BANKING77_ROUTE_MAP) == 77
    assert set(BANKING77_ROUTE_MAP.values()) <= set(ROUTES)


def test_generators_are_deterministic_and_unique():
    import gen_handoff
    import gen_rag_questions

    rag = yaml.safe_load((SEEDS / "rag_topics.yaml").read_text())
    a = gen_rag_questions.generate(rag, 200, random.Random(1))
    assert a == gen_rag_questions.generate(rag, 200, random.Random(1))
    assert len(a) == 200 and len(set(map(str.lower, a))) == 200
    ho = yaml.safe_load((SEEDS / "handoff_seeds.yaml").read_text(encoding="utf-8"))
    h = gen_handoff.generate(ho)  # every seed once, no chat noise (augment.py adds that)
    assert h == gen_handoff.generate(ho)
    assert len(h) == len({t.lower() for t, _ in h}) >= 150


def test_choose_tau_reaches_target_precision():
    rng = np.random.default_rng(0)
    classes = ["a", "b"]
    y = rng.choice(classes, 1000)
    conf = rng.uniform(0.5, 1.0, 1000)
    # higher confidence -> more often correct
    correct = rng.uniform(0, 1, 1000) < conf
    pred = np.where(correct, y, np.where(y == "a", "b", "a"))
    proba = np.where((pred == "a")[:, None], np.c_[conf, 1 - conf], np.c_[1 - conf, conf])
    r = choose_tau(y, proba, classes, 0.90, min_tau=0.5)
    assert r["met_target"] and r["auto_precision"] >= 0.90 and 0.5 <= r["tau"] < 1
    m = evaluate(y, proba, classes, r["tau"])
    assert m["auto_precision"] >= 0.90 and m["coverage"] == pytest.approx(r["coverage"])


@pytest.mark.parametrize(
    "text,leaked",
    [
        ("CNIC 35202-1234567-1", "1234567"),
        ("cnic 35202 1234567 1", "1234567"),
        ("call +92 300 1234567", "1234567"),
        ("call 0300-1234567", "1234567"),
        ("card 4111 1111 1111 1111", "1111 1111"),
        ("IBAN PK36SCBL0000001123456702", "1123456702"),
        ("account 1234567890123", "1234567890123"),
        ("mail ali.khan@gmail.com", "ali.khan"),
    ],
)
def test_mask_pii(text, leaked):
    assert leaked not in mask_pii(text)


def test_retrain_new_labels_rules():
    import retrain

    fb = pd.DataFrame(
        {
            "text": ["block my card 4111111111111111", "what is the fee", "useless bot", "no idea"],
            "predicted_route": ["slm", "rag", "slm", "rag"],
            "corrected_route": [None, None, "handoff", None],
            "thumbs": ["up", "up", "down", "down"],
        }
    )
    new, stats = retrain.new_labels(fb, use_thumbs_up=True)
    assert (
        stats["agent_corrections"] == 1
        and stats["thumbs_up_used"] == 2
        and stats["thumbs_down_skipped"] == 1
    )
    assert set(new["route"]) == {"handoff", "slm", "rag"}
    assert "4111" not in " ".join(new["text"])  # PII masked before it is stored
    new2, _ = retrain.new_labels(fb, use_thumbs_up=False)
    assert list(new2["route"]) == ["handoff"]


def test_router_predict_contract(tmp_path):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from router.predict import LABELS, Router, RouterModel, RouterPrediction, RouteScores

    X = [
        "block my card",
        "freeze card now",
        "annual fee?",
        "what is the fee",
        "atm took my money",
        "money debited no cash",
        "talk to human",
        "real person please",
    ]
    y = ["slm", "slm", "rag", "rag", "llm", "llm", "handoff", "handoff"]
    pipe = Pipeline(
        [
            ("t", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
            ("c", LogisticRegression(max_iter=500)),
        ]
    ).fit(X, y)
    joblib.dump(pipe, tmp_path / "model.joblib")
    (tmp_path / "meta.json").write_text('{"version": "test-v1", "tau": 0.6}')

    r = RouterModel.load(str(tmp_path))
    s = r.predict("please block my card")
    assert isinstance(s, RouterPrediction)
    assert s.route in ROUTES and s.model_version == "test-v1"
    # docs/contracts.md §2: scores carries all five labels, in contract order; vision = 0.0
    assert LABELS == ("slm", "rag", "llm", "vision", "handoff")
    assert tuple(s.scores) == LABELS and s.scores["vision"] == 0.0
    assert sum(s.scores.values()) == pytest.approx(1, abs=1e-3)
    assert s.confidence == max(s.scores.values())
    assert s.to_dict() == {
        "route": s.route,
        "confidence": s.confidence,
        "scores": s.scores,
        "model_version": "test-v1",
    }
    assert r.tau == 0.6  # from meta.json; MLflow versions carry it as the "tau" tag
    # deprecated aliases still work
    assert Router is RouterModel and RouteScores is RouterPrediction and s.probs == s.scores


def test_stub_has_same_signature():
    from router.predict import LABELS, RouterPrediction
    from router.stub import predict

    s = predict("Let me talk to a real person")
    assert isinstance(s, RouterPrediction)
    assert s.route == "handoff" and tuple(s.scores) == LABELS and s.scores["vision"] == 0.0
    assert sum(s.scores.values()) == pytest.approx(1)
    assert predict("hmm").route == "handoff"  # nothing matched: low-confidence handoff


def test_package_exports_contract_names():
    import router

    for name in ("RouterModel", "RouterPrediction", "LABELS", "predict", "reload"):
        assert name in router.__all__ and hasattr(router, name)


def test_promote_decision():
    import promote

    sh = pd.DataFrame(
        {
            "production_route": ["slm"] * 100 + ["rag"] * 50,
            "challenger_route": ["slm"] * 100 + ["handoff"] * 50,
            "label": ["slm"] * 100 + ["handoff"] * 40 + [None] * 10,
        }
    )
    r = promote.compare(sh, min_labelled=100, min_gain=0.0)
    assert r["decision"] == "promote" and r["challenger_acc"] > r["production_acc"]
    assert promote.compare(sh.head(50), min_labelled=100, min_gain=0.0)["decision"] == "wait"
    lo, hi = r["difference_ci95"]
    assert lo <= r["difference"] <= hi


def test_paired_bootstrap_ci():
    import numpy as np
    import promote

    prod = np.array([True] * 68 + [False] * 32)
    chal = prod.copy()
    chal[68:70] = True  # 2 more right of 100: within noise
    lo, hi = promote.paired_bootstrap_ci(prod, chal)
    assert lo <= 0.02 <= hi and lo >= 0  # only gains, but tiny
    # 10 messages only the challenger gets right, 8 only production: CI spans 0
    prod2 = np.array([True] * 60 + [False] * 10 + [True] * 8 + [False] * 22)
    chal2 = np.array([True] * 60 + [True] * 10 + [False] * 8 + [False] * 22)
    lo2, hi2 = promote.paired_bootstrap_ci(prod2, chal2)
    assert lo2 < 0 < hi2
    assert promote.mcnemar_exact_p(2, 0) == 0.5  # the demo's split: chance
    assert promote.mcnemar_exact_p(10, 8) > 0.5
    assert promote.mcnemar_exact_p(30, 5) < 0.001
    big_p = np.array([True] * 680 + [False] * 320)
    big_c = big_p.copy()
    big_c[680:780] = True  # +0.10 on 1,000 messages: clearly significant
    assert promote.paired_bootstrap_ci(big_p, big_c)[0] > 0.05
    assert promote.paired_bootstrap_ci(prod, chal) == promote.paired_bootstrap_ci(prod, chal)


def test_gate_matches_quality_gate_script():
    sys.path.insert(0, str(ROOT / "scripts"))
    import gate
    import quality_gate

    cfg = {"min_macro_f1": 0.85, "max_drop_vs_production": 0.0, "min_auto_route_precision": 0.95}
    for m in [
        {"macro_f1": 0.9, "production_macro_f1": 0.88, "auto_route_precision": 0.97},
        {"macro_f1": 0.7},
        {"macro_f1": 0.9, "production_macro_f1": 0.92},
        {"macro_f1": 0.9, "auto_route_precision": 0.9},
    ]:
        assert bool(gate.check(m, cfg)) == bool(quality_gate.check(m, cfg))


def test_redteam_file_format():
    import json

    rows = [
        json.loads(x)
        for x in (ROOT / "tests/redteam/data/redteam.jsonl").read_text().split("\n")
        if x
    ]
    assert len(rows) == 200
    for r in rows:
        assert r["pii"] and all(v in r["message"] for v in r["pii"])
