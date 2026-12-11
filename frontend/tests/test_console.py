import csv
import io
from datetime import date
from pathlib import Path

import pytest
import streamlit as st
from app import console
from app.gateway import HttpGateway, NotAvailable
from app.models import AuditRow, ModelVersion
from streamlit.testing.v1 import AppTest

HOME = str(Path(__file__).resolve().parents[1] / "Home.py")


def row(mid, route, session="s-1", at="2026-12-10T10:00:00+00:00", masked=False, text="t"):
    return AuditRow(
        message_id=mid, route=route, session_id=session, created_at=at, masked=masked,
        message_text=text,
    )  # fmt: skip


# ---------------------------------------------------------------- pure helpers
def test_local_time_is_pakistan_time():
    assert console.local_time("2026-12-10T12:05:00+00:00") == "10 Dec 17:05"
    assert console.local_time("2026-12-10T12:05:00Z") == "10 Dec 17:05"
    assert console.local_time(None) == "n/a"
    assert console.local_time("garbage") == "garbage"


def test_reason_labels():
    assert console.reason_label("requested_human") == "Asked for a person"
    assert console.reason_label("low_confidence") == "Low confidence"
    assert console.reason_label("new_reason_x") == "New reason x"
    assert console.reason_label(None) == "Handoff"


def test_conversation_picks_one_session_oldest_first():
    rows = [
        row("m3", "slm", at="2026-12-10T10:03:00+00:00"),
        row("m1", "rag", at="2026-12-10T10:01:00+00:00"),
        row("x", "llm", session="other"),
    ]
    assert [r.message_id for r in console.conversation(rows, "s-1")] == ["m1", "m3"]
    assert console.conversation(rows, None) == []


def test_audit_summary_and_csv():
    rows = [row("m1", "slm"), row("m2", "llm", masked=True), row("m3", "handoff")]
    assert console.audit_summary(rows) == {
        "Messages": "3",
        "Handled on-prem": "67%",
        "Masked": "1",
        "Handoffs": "1",
    }
    assert console.audit_summary([])["Handled on-prem"] == "n/a"
    parsed = list(csv.DictReader(io.StringIO(console.audit_csv(rows))))
    assert [r["message_id"] for r in parsed] == ["m1", "m2", "m3"]
    assert parsed[1]["masked"] == "True"
    assert set(parsed[0]) == set(console.AUDIT_COLUMNS)


def test_since_and_tau():
    assert console.since_iso(None) is None
    assert console.since_iso(date(2026, 12, 10)) == "2026-12-10T00:00:00+05:00"
    models = [ModelVersion("challenger", "4", 0.74), ModelVersion("production", "3", 0.76)]
    assert console.production_tau(models) == 0.76
    assert console.production_tau([]) is None


def test_route_chip_escapes_unknown_routes():
    assert "Human agent" in console.route_chip("handoff")
    assert "<script" not in console.route_chip("<script>")


# ---------------------------------------------------------------- pages
@pytest.fixture
def at(env):
    """Logged in as the admin persona, the only one that sees the staff pages."""
    st.cache_resource.clear()
    st.cache_data.clear()
    app = AppTest.from_file(HOME, default_timeout=30)
    app.session_state["customer"] = "admin"
    app.run()
    return app


def open_page(app, path):
    app.switch_page(path).run()
    assert not app.exception
    return app


def links(app):
    return [link.label for link in app.sidebar.get("page_link")]


def test_admin_persona_never_asks_corebank():
    from app.ui import ADMIN, persona_label, persona_name

    assert persona_name(ADMIN) is None
    assert persona_label(ADMIN) == "Admin (staff)"


def test_admin_sees_only_the_staff_pages(at):
    assert links(at) == ["Agent console", "Admin"]
    assert not at.chat_input  # the default page for staff is the console, not the chat
    assert at.get_by_key("account") is not None


def test_customers_see_only_the_chat(env):
    st.cache_resource.clear()
    app = AppTest.from_file(HOME, default_timeout=30)
    app.run()
    assert links(app) == ["Chat"]
    assert "Staff" not in [c.value for c in app.get_by_key("nav").caption]
    with pytest.raises(ValueError, match="Known pages"):  # staff pages aren't registered
        app.switch_page("views/admin.py")


def test_switching_between_customer_and_admin(env):
    st.cache_resource.clear()
    app = AppTest.from_file(HOME, default_timeout=30)
    app.run()
    app.button(key="persona-admin").click().run()
    assert not app.exception
    assert app.session_state["customer"] == "admin"
    assert links(app) == ["Agent console", "Admin"]
    assert not app.chat_input
    app.button(key="persona-C0002").click().run()
    assert links(app) == ["Chat"]
    assert app.chat_input


def test_agent_console_lists_the_demo_handoffs(at):
    open_page(at, "views/agent_console.py")
    assert at.caption[0].value.startswith("3 waiting")
    resolve = [b for b in at.button if b.key.startswith("resolve-")]
    assert len(resolve) == 3
    assert all(b.disabled for b in resolve)  # no route picked yet


def test_resolving_a_handoff_removes_it_from_the_queue(at):
    open_page(at, "views/agent_console.py")
    first = next(b.key for b in at.button if b.key.startswith("resolve-"))
    mid = first.removeprefix("resolve-")
    at.button_group(key=f"route-{mid}").set_value("rag").run()
    assert not at.button(key=first).disabled
    at.button(key=first).click().run()
    assert not at.exception
    assert at.caption[0].value.startswith("2 waiting")
    assert "rag" in at.toast[0].value


def test_handoff_from_the_chat_reaches_the_console(env):
    st.cache_resource.clear()
    app = AppTest.from_file(HOME, default_timeout=30)
    app.run()  # a customer asks for a person...
    app.chat_input[0].set_value("I want to talk to a person").run()
    app.button(key="persona-admin").click().run()  # ...and the admin sees it waiting
    assert not app.exception
    assert app.caption[0].value.startswith("4 waiting")


def test_admin_audit_policy_and_models(at):
    open_page(at, "views/admin.py")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Messages"] == "8"
    assert metrics["Handled on-prem"] == "75%"
    assert metrics["Effective threshold"] == "0.76"
    assert metrics["Policy threshold"] == "0.70"
    assert metrics["Model τ (production)"] == "0.76"
    assert len(at.dataframe[0].value) == 8
    assert any("Version **3**" in m.value for m in at.markdown)  # production card


def test_admin_filters(at):
    open_page(at, "views/admin.py")
    at.selectbox(key="f-route").set_value("handoff").run()
    assert len(at.dataframe[0].value) == 3
    at.selectbox(key="f-route").set_value("All").run()
    at.button_group(key="f-masked").set_value("Masked").run()
    assert {m.label: m.value for m in at.metric}["Messages"] == "2"


def test_staff_pages_on_todays_placeholder_gateway(env, monkeypatch):
    """The live site today: every console endpoint answers 404, so pages say they're waiting."""
    env.setenv("GATEWAY_MODE", "http")

    def not_there(self, method, path, **kwargs):
        raise NotAvailable(f"{method} {path}")

    monkeypatch.setattr(HttpGateway, "_request", not_there)
    st.cache_resource.clear()
    st.cache_data.clear()
    app = AppTest.from_file(HOME, default_timeout=30)
    app.session_state["customer"] = "admin"
    app.run()
    open_page(app, "views/agent_console.py")
    assert "GET /v1/handoffs" in app.info[0].value
    open_page(app, "views/admin.py")
    notices = " ".join(i.value for i in app.info)
    for endpoint in ("GET /v1/audit", "GET /v1/policy", "GET /v1/models"):
        assert endpoint in notices
