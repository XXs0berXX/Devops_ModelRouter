"""Shadow mode (contracts §7.3): what the challenger row holds, and when there is none.

No MLflow and no trained model here: the registry lookup and the model loader are
injected, and the "models" are small fakes with the RouterModel interface.
"""

import asyncio

import pytest
from app import audit, shadow
from app.policy import Policy
from app.schemas import ChatRequest

URI = "models:/modelroute-router@challenger"


class FakePrediction:
    def __init__(self, route, confidence, version):
        self.route, self.confidence, self.version = route, confidence, version

    def to_dict(self):
        return {"route": self.route, "confidence": self.confidence, "model_version": self.version}


class FakeModel:
    def __init__(self, version, route="slm", confidence=0.95, tau=0.76):
        self.version, self.route, self.confidence, self.tau = version, route, confidence, tau
        self.calls = 0

    def predict(self, message):
        self.calls += 1
        return FakePrediction(self.route, self.confidence, self.version)


class Registry:
    """Stands in for MLflow: which version @challenger points to, and the loader."""

    def __init__(self, version="modelroute-router:v2", **model_kwargs):
        self.version = version
        self.loads = 0
        self.fail = False
        self.model_kwargs = model_kwargs

    def alias_version(self, uri):
        assert uri == URI
        return self.version

    def load(self, uri):
        if self.fail:
            raise OSError("registry down")
        self.loads += 1
        return FakeModel(self.version, **self.model_kwargs)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(reg, clock=None):
    return shadow.Shadow(
        URI,
        reload_seconds=300,
        alias_version=reg.alias_version,
        load_model=reg.load,
        clock=clock or Clock(),
    )


def req(message="please block my card", **kw):
    return ChatRequest(message=message, **kw)


# ---------------------------------------------------------------- the challenger URI
def test_challenger_uri_follows_the_production_alias(monkeypatch):
    monkeypatch.delenv("ROUTER_CHALLENGER_URI", raising=False)
    assert shadow.challenger_uri("models:/modelroute-router@production") == URI
    # a local folder, a run or the stub has no registry alias to shadow
    assert shadow.challenger_uri("/srv/ml/models/router") is None
    assert shadow.challenger_uri("models:/modelroute-router/3") is None
    assert shadow.challenger_uri(None) is None
    monkeypatch.setenv("ROUTER_CHALLENGER_URI", "models:/other@challenger")
    assert shadow.challenger_uri("/local") == "models:/other@challenger"


# ---------------------------------------------------------------- the row
def test_row_holds_the_challengers_decided_route_and_version():
    s = make(Registry())
    row = s.entry(req(), "m-1", Policy(), production_version="modelroute-router:v1")
    assert row == audit.ShadowEntry(
        message_id="m-1", challenger_route="slm", challenger_version="modelroute-router:v2"
    )


def test_challenger_goes_through_the_same_policy_with_its_own_tau():
    # 0.80 is above the policy's 0.70 but below this challenger's τ 0.85: production's
    # audit_log.route would say handoff in that case, so the shadow row must too.
    s = make(Registry(confidence=0.80, tau=0.85))
    row = s.entry(req(), "m-1", Policy(), production_version="modelroute-router:v1")
    assert row.challenger_route == "handoff"


def test_no_row_for_a_photo_or_when_the_challenger_is_production():
    s = make(Registry())
    policy = Policy()
    assert s.entry(req(has_image=True), "m-1", policy, "modelroute-router:v1") is None
    # after a promotion @challenger still points at the version that is now production
    assert s.entry(req(), "m-2", policy, "modelroute-router:v2") is None


def test_no_challenger_alias_means_no_row():
    reg = Registry(version=None)
    s = make(reg)
    assert s.entry(req(), "m-1", Policy(), "modelroute-router:v1") is None
    assert reg.loads == 0


def test_a_challenger_that_fails_to_load_only_stops_shadow_mode():
    reg = Registry()
    reg.fail = True
    s = make(reg)
    assert s.entry(req(), "m-1", Policy(), "modelroute-router:v1") is None
    assert s.model is None


# ---------------------------------------------------------------- reload (§7.4)
def test_a_new_challenger_is_picked_up_after_the_reload_interval():
    reg, clock = Registry(), Clock()
    s = make(reg, clock)
    s.refresh()
    assert s.model.version == "modelroute-router:v2" and reg.loads == 1

    reg.version = "modelroute-router:v3"  # retrain.py registered a new challenger
    clock.t = 299
    s.refresh()
    assert s.model.version == "modelroute-router:v2"  # not checked yet
    clock.t = 301
    s.refresh()
    assert s.model.version == "modelroute-router:v3" and reg.loads == 2

    clock.t = 700
    s.refresh()
    assert reg.loads == 2  # same version: no reload


def test_challenger_is_dropped_when_its_alias_is_removed():
    reg, clock = Registry(), Clock()
    s = make(reg, clock)
    s.refresh()
    reg.version = None  # promote.py --rollback takes @challenger off
    clock.t = 301
    s.refresh()
    assert s.model is None


# ---------------------------------------------------------------- off the request path
def test_schedule_writes_the_row_in_the_background(monkeypatch):
    written = []

    async def record(entry):
        written.append(entry)

    monkeypatch.setattr(shadow, "shadow", make(Registry()))
    monkeypatch.setattr(audit.store, "enabled", True)
    monkeypatch.setattr(audit, "record", record)

    async def main():
        shadow.schedule(req(), "m-1", Policy(), "modelroute-router:v1")
        assert written == []  # not written on the request path
        await asyncio.gather(*shadow._tasks)

    asyncio.run(main())
    assert [w.challenger_version for w in written] == ["modelroute-router:v2"]


def test_a_failing_challenger_never_raises(monkeypatch):
    class Broken(FakeModel):
        def predict(self, message):
            raise RuntimeError("boom")

    s = make(Registry())
    s.refresh()
    s._model = Broken("modelroute-router:v2")
    monkeypatch.setattr(shadow, "shadow", s)
    monkeypatch.setattr(audit.store, "enabled", True)

    async def main():
        shadow.schedule(req(), "m-1", Policy(), "modelroute-router:v1")
        await asyncio.gather(*shadow._tasks)

    asyncio.run(main())  # logged and dropped, nothing raised


@pytest.mark.parametrize("enabled, image", [(False, False), (True, True)])
def test_nothing_is_scheduled_without_a_database_or_for_a_photo(monkeypatch, enabled, image):
    monkeypatch.setattr(shadow, "shadow", make(Registry()))
    monkeypatch.setattr(audit.store, "enabled", enabled)

    async def main():
        shadow.schedule(req(has_image=image), "m-1", Policy(), "modelroute-router:v1")
        return len(shadow._tasks)

    assert asyncio.run(main()) == 0


def test_shadow_mode_is_off_with_the_stub(monkeypatch):
    # gateway/conftest.py sets ROUTER_STUB=1 for every test
    monkeypatch.setenv("ROUTER_MODEL_URI", "models:/modelroute-router@production")
    assert shadow._build() is None
    monkeypatch.setenv("ROUTER_STUB", "0")
    monkeypatch.setenv("SHADOW_MODE", "0")
    assert shadow._build() is None
    monkeypatch.setenv("SHADOW_MODE", "1")
    assert shadow._build().uri == URI
