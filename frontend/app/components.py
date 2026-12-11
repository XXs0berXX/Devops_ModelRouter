"""The chat's building blocks: messages, the route trail, thinking dots, account menu.

`route_trail_html` is a pure function (easy to test). The rest render with Streamlit.
Gateway text is always rendered with st.markdown (escaped), never as raw HTML.
"""

from __future__ import annotations

import html
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import streamlit as st

from .models import ChatResponse, Citation
from .ui import PKT

# Small stroke icons (24x24), drawn in the current text colour. No emoji anywhere.
_SVG = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{}</svg>'
)
ICONS = {
    "shield": '<path d="M12 3l7 3v5c0 4.5-3 8.3-7 10-4-1.7-7-5.5-7-10V6l7-3z"/>',
    "book": '<path d="M5 4.5A1.5 1.5 0 0 1 6.5 3H19v15H6.5A1.5 1.5 0 0 0 5 19.5z"/>'
    '<path d="M5 19.5A1.5 1.5 0 0 0 6.5 21H19"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/>'
    '<path d="M21 16l-5-5-9 9"/>',
    "cloud": '<path d="M7 18h10a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.2 9.2 4.4 4.4 0 0 0 7 18z"/>',
    "person": '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 3.6-7 8-7s8 3 8 7"/>',
    "route": '<circle cx="6" cy="18" r="2"/><circle cx="18" cy="6" r="2"/>'
    '<path d="M8 18h6a4 4 0 0 0 0-8h-4a4 4 0 0 1 0-8h6"/>',
    "sparkle": '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5L18 18'
    'M6 18l2.5-2.5M15.5 8.5L18 6"/>',
}


def icon(name: str) -> str:
    return _SVG.format(ICONS[name])


@dataclass(frozen=True)
class RouteMeta:
    label: str
    place: str
    icon: str


ROUTE_META = {
    "slm": RouteMeta("SLM", "on-prem", "shield"),
    "rag": RouteMeta("Bank docs", "on-prem", "book"),
    "vision": RouteMeta("Vision", "on-prem", "image"),
    "llm": RouteMeta("Cloud LLM", "masked", "cloud"),
    "handoff": RouteMeta("Human agent", "", "person"),
}

WAITING = "Waiting for the gateway to report this step"


def _step(i: int, on: bool, label: str, title: str) -> str:
    cls = "rt-step" if on else "rt-step off"
    return (
        f'<span class="{cls}" style="--i:{i}" title="{html.escape(title)}">'
        f'<i class="rt-dot"></i>{html.escape(label)}</span>'
        f'<span class="rt-line" style="--i:{i}"></span>'
    )


def route_trail_html(resp: ChatResponse, threshold: float | None, animate: bool) -> str:
    """The step trail, route chip and confidence bar under a bot reply.

    Steps the gateway doesn't report (no `decision` yet) are dimmed, never invented.
    """
    d = resp.decision
    if d is not None and d.masked is not None:
        masked = _step(
            0,
            True,
            "PII masked" if d.masked else "No masking needed",
            "Personal data was masked before leaving the bank"
            if d.masked
            else "The message stayed inside the bank",
        )
    else:
        masked = _step(0, False, "Masking", WAITING)
    if d is not None and d.router_version:
        classified = _step(
            1, True, f"Classified · {d.router_version}", "The router model that chose the route"
        )
    else:
        classified = _step(1, False, "Classified", WAITING)
    if d is not None and d.policy_version is not None:
        policy = _step(2, True, f"Policy v{d.policy_version}", "Checked against the bank policy")
    else:
        policy = _step(2, False, "Policy", WAITING)

    meta = ROUTE_META.get(resp.route, RouteMeta(resp.route.upper(), "", "route"))
    place = f' <span class="rt-place">· {html.escape(meta.place)}</span>' if meta.place else ""
    route_cls = html.escape(resp.route if resp.route in ROUTE_META else "other")
    chip = (
        f'<span class="rt-chip rt-{route_cls}" style="--i:3">'
        f"{icon(meta.icon)}{html.escape(meta.label)}{place}</span>"
    )

    confidence = min(max(resp.confidence, 0.0), 1.0)
    pct = round(confidence * 100)
    low = threshold is not None and confidence < threshold
    tick = ""
    if threshold is not None:
        tick = (
            f'<div class="rt-tick" style="left:{threshold * 100:.0f}%" '
            f'title="Below this the message goes to a person">'
            f"<span>τ {threshold:.2f}</span></div>"
        )
    bar = (
        '<div class="rt-conf"><span class="rt-label">confidence</span>'
        f'<div class="rt-bar"><div class="rt-fill{" low" if low else ""}" '
        f'style="--w:{pct}%"></div>{tick}</div>'
        f'<span class="rt-pct">{pct}%</span></div>'
    )
    cls = "rt rt-anim" if animate else "rt"
    steps = f'<div class="rt-steps">{masked}{classified}{policy}{chip}</div>'
    return f'<div class="{cls}">{steps}{bar}</div>'


def _cell(value: Any) -> str:
    if value is None or value == "":
        return '<span class="na">n/a</span>'
    return html.escape(str(value))


def decision_rows(resp: ChatResponse) -> list[tuple[str, Any]]:
    """Every value comes from the gateway's reply; None when it didn't send one."""
    d = resp.decision
    return [
        ("Route", resp.route),
        ("Confidence", f"{resp.confidence:.0%}"),
        ("Reason", d and d.reason),
        ("Backend", d and d.backend),
        ("Model", d and d.model),
        ("Latency", f"{d.latency_ms} ms" if d and d.latency_ms is not None else None),
        ("Masked before cloud", None if not d or d.masked is None else "yes" if d.masked else "no"),
        ("Router version", d and d.router_version),
        ("Policy version", d and d.policy_version),
        ("Message id", resp.message_id),
    ]


def decision_html(resp: ChatResponse, source: str) -> str:
    cells = "".join(
        f"<dt>{html.escape(name)}</dt><dd>{_cell(value)}</dd>"
        for name, value in decision_rows(resp)
    )
    return f'<dl class="why">{cells}</dl><p class="why-src">{html.escape(source)}</p>'


def _doc_name(c: Citation) -> str:
    name = c.title or c.source or ""
    return name.removeprefix("Rahbar Bank ").strip() or name


def sources_html(citations: tuple[Citation, ...]) -> str:
    """Numbered sources under a rag reply; each [n] matches a marker in the reply text.

    Everything comes from the gateway, so all of it is escaped. No citations, no block.
    """
    if not citations:
        return ""
    rows = []
    for c in citations:
        num = f'<span class="src-n">{c.id}</span>' if c.id is not None else ""
        sec = f'<span class="src-sec">· {html.escape(c.section)}</span>' if c.section else ""
        tip = f' title="{html.escape(c.snippet)}"' if c.snippet else ""
        rows.append(
            f'<li class="src-row"{tip}>{num}'
            f'<span class="src-doc">{html.escape(_doc_name(c))}</span>{sec}</li>'
        )
    return f'<div class="src"><span class="src-label">Sources</span><ol>{"".join(rows)}</ol></div>'


# ---------------------------------------------------------------- Streamlit parts
def split_prompt(value: Any) -> tuple[str, bytes | None] | None:
    """Text and optional photo from st.chat_input (or a plain string from a suggestion)."""
    if value is None:
        return None
    if isinstance(value, str):
        text, image = value, None
    else:
        files = list(getattr(value, "files", None) or [])
        text = getattr(value, "text", "") or ""
        image = files[0].getvalue() if files else None
    text = text.strip()
    if not text and image is None:
        return None
    return text, image


def user_message(i: int, text: str, image: bytes | None = None) -> None:
    # Plain, escaped text in our own bubble (customers' text is never rendered as markup).
    with st.container(key=f"msg-user-{i}"):
        if image is not None:
            st.image(image, width=220)
        if text:
            st.html(f'<div class="bubble-user">{html.escape(text)}</div>')


@dataclass(frozen=True)
class ReplyActions:
    """What the buttons under a reply do. Home.py supplies them."""

    on_vote: Callable[[int, str], None]
    on_verify: Callable[[int, str], None]
    sms_inbox: Callable[[], list[dict]]


def bot_message(
    i: int,
    entry: dict,
    threshold: float | None,
    animate: bool,
    source: str,
    actions: ReplyActions,
) -> None:
    resp: ChatResponse | None = entry.get("resp")
    if resp is None:  # the gateway failed
        with st.container(key=f"msg-error-{i}"):
            st.markdown(f":material/error: {entry['text']}")
        return
    with st.container(key=f"msg-bot-{i}"):
        st.markdown(resp.reply)
        if resp.citations:
            st.html(sources_html(resp.citations))
        if resp.action is not None and resp.action.status == "otp_required":
            otp_box(i, entry, actions)
        st.html(route_trail_html(resp, threshold, animate))
        with st.expander("Why this route", icon=":material/route:"):
            st.html(decision_html(resp, source))
        feedback_row(i, entry, actions.on_vote)


def feedback_row(i: int, entry: dict, on_vote: Callable[[int, str], None]) -> None:
    resp: ChatResponse = entry["resp"]
    rating = entry.get("rating")
    waiting = resp.message_id is None  # today's placeholder gateway sends no message id
    tip = "Feedback needs a message id from the gateway" if waiting else None
    with st.container(key=f"fb-{i}", horizontal=True, vertical_alignment="center"):
        for value, ic, label in (
            ("up", "thumb_up", "Helpful"),
            ("down", "thumb_down", "Not helpful"),
        ):
            st.button(
                "",
                key=f"fb-{value}-{i}",
                icon=f":material/{ic}:",
                help=tip or label,
                type="primary" if rating == value else "tertiary",
                disabled=waiting or rating == value,
                on_click=on_vote,
                args=(i, value),
            )
        if rating:
            st.caption("Thanks for the feedback.")


OTP_FINAL = {404, 409, 410, 423}  # unknown, already used, expired, locked: no retry


def _clock(expires_at: str | None) -> str | None:
    if not expires_at:
        return None
    try:
        when = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return when.astimezone(PKT).strftime("%H:%M")


def otp_box(i: int, entry: dict, actions: ReplyActions) -> None:
    resp: ChatResponse = entry["resp"]
    action = resp.action
    assert action is not None
    otp = entry.get("otp", {})
    with st.container(key=f"otp-{i}"):
        if otp.get("status") == "done":
            st.markdown(f":material/check_circle: {otp.get('message') or 'Confirmed.'}")
            return
        if otp.get("status") == "failed":
            st.markdown(f":material/block: {otp.get('message')}")
            return
        sent_to = action.sent_to or "your phone"
        expires = _clock(action.expires_at)
        st.markdown(f":material/lock: **Enter the 6-digit code sent to {sent_to}**")
        if expires:
            st.caption(f"The code expires at {expires} (Pakistan time).")
        with (
            st.form(key=f"otp-form-{i}", border=False, clear_on_submit=True),
            st.container(horizontal=True, vertical_alignment="bottom"),
        ):
            code = st.text_input(
                "Code",
                key=f"otp-code-{i}",
                max_chars=6,
                placeholder="000000",
                label_visibility="collapsed",
            )
            confirmed = st.form_submit_button("Confirm", icon=":material/check:", type="primary")
        if confirmed:
            actions.on_verify(i, code)
            st.rerun()
        if otp.get("error"):
            st.caption(f":material/error: {otp['error']}")
        messages = actions.sms_inbox()
        if messages:
            with st.expander("SMS inbox (demo)", icon=":material/sms:"):
                for m in messages:
                    st.html(
                        f'<div class="sms"><span>{html.escape(str(m.get("created_at", "")))}</span>'
                        f"{html.escape(str(m.get('message', '')))}</div>"
                    )


def thinking() -> None:
    with st.container(key="msg-thinking"):
        st.html('<div class="dots"><span></span><span></span><span></span></div>')


def brand(mock: bool) -> None:
    st.html(
        '<div class="brand"><span class="wordmark">Rahbar Chatbot</span>'
        '<span class="tag">Support · synthetic demo data</span></div>'
    )
    if mock:
        st.html(
            '<span class="pill" title="Laptop only: answers come from MockGateway">'
            "Mock gateway</span>"
        )


def account_menu(
    personas: tuple[str, ...],
    current: str,
    label: Callable[[str], str],
    on_switch: Callable[[str], None],
    staff: tuple[str, ...],
) -> None:
    """Claude-style account button pinned to the bottom-left of the sidebar."""
    is_staff = current in staff
    with (
        st.container(key="account"),
        st.popover(
            label(current),
            icon=":material/admin_panel_settings:" if is_staff else ":material/account_circle:",
            width="stretch",
        ),
    ):
        groups = (
            ("Synthetic customers", personas, "person"),
            ("Staff", staff, "admin_panel_settings"),
        )
        for title, users, ic in groups:
            st.caption(title)
            for uid in users:
                st.button(
                    label(uid),
                    key=f"persona-{uid}",
                    icon=":material/check:" if uid == current else f":material/{ic}:",
                    type="tertiary",
                    width="stretch",
                    disabled=uid == current,
                    on_click=on_switch,
                    args=(uid,),
                )


SUGGESTIONS: tuple[tuple[str, str], ...] = (
    ("Check my balance", ":material/account_balance_wallet:"),
    ("What are the fees for an Islamic account?", ":material/menu_book:"),
    ("Money was debited but no cash came out", ":material/report:"),
    ("I want to talk to a person", ":material/support_agent:"),
)


def empty_state(greeting: str, on_pick: Callable[[str], None]) -> None:
    st.html(
        f'<div class="hello">{icon("sparkle")}<h2>{html.escape(greeting)}</h2>'
        "<p>How can Rahbar help you today?</p></div>"
    )
    with st.container(key="suggestions"):
        cols = st.columns(2)
        for n, (text, ic) in enumerate(SUGGESTIONS):
            cols[n % 2].button(
                text, key=f"suggest-{n}", icon=ic, width="stretch", on_click=on_pick, args=(text,)
            )
