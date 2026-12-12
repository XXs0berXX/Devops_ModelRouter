import os

from app.policy import Policy
from app.schemas import ChatRequest

CONFIDENT_LLM = {"route": "llm", "confidence": 0.9, "model_version": "stub"}
UNSURE = {"route": "slm", "confidence": 0.3, "model_version": "stub"}

POLICY_V1 = "version: 1\nconfidence_threshold: 0.70\nroutes: {llm: {allow_cloud: true}}\n"
POLICY_V2_STRICTER = "version: 2\nconfidence_threshold: 0.95\nroutes: {llm: {allow_cloud: true}}\n"


def test_image_forces_vision_even_if_model_says_llm():
    d = Policy().decide(
        ChatRequest(message="my account was debited", has_image=True), CONFIDENT_LLM
    )
    assert d.route == "vision"
    assert d.reason == "image_present"


def test_low_confidence_becomes_handoff():
    d = Policy().decide(ChatRequest(message="hmm"), UNSURE)
    assert d.route == "handoff"
    assert d.reason.startswith("low_confidence")


def test_follows_model_when_confident():
    d = Policy().decide(ChatRequest(message="my account was debited"), CONFIDENT_LLM)
    assert d.route == "llm"
    assert d.policy_version >= 1


def test_only_llm_may_reach_the_cloud():
    p = Policy()
    assert p.allows_cloud("llm") is True
    assert p.requires_masking("llm") is True
    for route in ("slm", "rag", "vision", "handoff"):
        assert p.allows_cloud(route) is False


def test_hot_reload_picks_up_a_changed_threshold(tmp_path):
    f = tmp_path / "policy.yaml"
    f.write_text(POLICY_V1)
    p = Policy(str(f))
    pred = {"route": "llm", "confidence": 0.8, "model_version": "stub"}
    assert p.decide(ChatRequest(message="x"), pred).route == "llm"

    # Raise the bar above the prediction's confidence. No restart.
    f.write_text(POLICY_V2_STRICTER)
    # The policy notices an edit by the file's modification time. Two writes in the same
    # filesystem timestamp tick look identical, so move the time on, as a real edit would.
    bumped = os.path.getmtime(f) + 5
    os.utime(f, (bumped, bumped))
    d = p.decide(ChatRequest(message="x"), pred)
    assert d.route == "handoff"
    assert d.policy_version == 2
