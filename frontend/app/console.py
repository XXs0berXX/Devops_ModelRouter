"""Agent console and admin pages: data helpers (pure) and their Streamlit parts.

Every value shown comes from the gateway (or MockGateway on a laptop). Message text is
the masked text from the audit log: the console never sees raw customer text.
"""

from __future__ import annotations

import csv
import html
import io
from collections.abc import Callable, Sequence
from dataclasses import asdict, fields
from datetime import date, datetime

import streamlit as st

from .components import ROUTE_META, icon
from .gateway import NotAvailable
from .models import CORRECTABLE_ROUTES, AuditRow, Handoff, ModelVersion, Policy
from .ui import PKT

REASONS = {
    "requested_human": "Asked for a person",
    "low_confidence": "Low confidence",
    "masking_failed": "Masking failed",
}
AUDIT_COLUMNS = [f.name for f in fields(AuditRow)]


# ---------------------------------------------------------------- pure helpers
def local_time(iso: str | None) -> str:
    """'2026-12-10T12:05:00+00:00' -> '10 Dec 17:05' in Pakistan time."""
    if not iso:
        return "n/a"
    try:
        when = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return iso
    if when.tzinfo is None:
        when = when.replace(tzinfo=PKT)
    return when.astimezone(PKT).strftime("%d %b %H:%M")


def reason_label(reason: str | None) -> str:
    if not reason:
        return "Handoff"
    return REASONS.get(reason, reason.replace("_", " ").capitalize())


def conversation(rows: Sequence[AuditRow], session_id: str | None) -> list[AuditRow]:
    """The messages of one chat session, oldest first."""
    if not session_id:
        return []
    picked = [r for r in rows if r.session_id == session_id]
    return sorted(picked, key=lambda r: r.created_at or "")


def audit_csv(rows: Sequence[AuditRow]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=AUDIT_COLUMNS)
    writer.writeheader()
    for row in rows:
        writer.writerow(asdict(row))
    return out.getvalue()


def audit_summary(rows: Sequence[AuditRow]) -> dict[str, str]:
    total = len(rows)
    if not total:
        return {"Messages": "0", "Handled on-prem": "n/a", "Masked": "0", "Handoffs": "0"}
    on_prem = sum(1 for r in rows if r.route != "llm")
    return {
        "Messages": str(total),
        "Handled on-prem": f"{on_prem / total:.0%}",
        "Masked": str(sum(1 for r in rows if r.masked)),
        "Handoffs": str(sum(1 for r in rows if r.route == "handoff")),
    }


def since_iso(day: date | None) -> str | None:
    """Start of the chosen day in Pakistan time, as the ISO string /v1/audit takes."""
    if day is None:
        return None
    return datetime(day.year, day.month, day.day, tzinfo=PKT).isoformat()


def production_tau(models: Sequence[ModelVersion]) -> float | None:
    return next((m.tau for m in models if m.alias == "production"), None)


def route_chip(route: str) -> str:
    meta = ROUTE_META.get(route)
    label = meta.label if meta else route.upper()
    cls = html.escape(route if meta else "other")
    ic = icon(meta.icon) if meta else ""
    return f'<span class="rt-chip rt-{cls} small">{ic}{html.escape(label)}</span>'


# ---------------------------------------------------------------- Streamlit parts
def waiting(e: NotAvailable) -> None:
    st.info(str(e), icon=":material/hourglass_top:")


def page_header(title: str, subtitle: str) -> None:
    st.html(
        f'<div class="page-head"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>'
    )


def handoff_card(
    h: Handoff,
    customer_label: str,
    history: list[AuditRow] | None,
    on_resolve: Callable[[Handoff], None],
) -> None:
    with st.container(key=f"handoff-{h.message_id}"):
        conf = f" · {h.confidence:.0%} confidence" if h.confidence is not None else ""
        st.html(
            '<div class="ho-head">'
            f"<b>{html.escape(customer_label)}</b>"
            f'<span class="ho-meta">{html.escape(local_time(h.created_at))}{conf}</span>'
            f'<span class="pill">{html.escape(reason_label(h.reason))}</span></div>'
            f'<div class="ho-text">{html.escape(h.message_text or "(no text)")}</div>'
        )
        earlier = [r for r in (history or []) if r.message_id != h.message_id]
        if earlier:
            with st.expander(f"Earlier in this chat ({len(earlier)})", icon=":material/forum:"):
                for r in earlier:
                    st.html(
                        f'<div class="ho-line"><span>{html.escape(local_time(r.created_at))}</span>'
                        f"{route_chip(r.route)} {html.escape(r.message_text or '')}</div>"
                    )
        with st.container(horizontal=True, vertical_alignment="bottom"):
            st.segmented_control(
                "Correct route",
                CORRECTABLE_ROUTES,
                key=f"route-{h.message_id}",
                format_func=lambda r: ROUTE_META[r].label,
            )
            st.button(
                "Resolve",
                key=f"resolve-{h.message_id}",
                icon=":material/check:",
                type="primary",
                disabled=not st.session_state.get(f"route-{h.message_id}"),
                on_click=on_resolve,
                args=(h,),
            )


def policy_panel(policy: Policy, tau: float | None) -> None:
    with st.container(horizontal=True, key="policy-metrics"):
        st.metric(
            "Effective threshold",
            f"{policy.effective_threshold:.2f}"
            if policy.effective_threshold is not None
            else "n/a",
            help="max(policy threshold, model τ). Below it, a message goes to a person.",
        )
        st.metric(
            "Policy threshold",
            f"{policy.confidence_threshold:.2f}"
            if policy.confidence_threshold is not None
            else "n/a",
            help="Set by the bank in policies/policy.yaml.",
        )
        st.metric(
            "Model τ (production)",
            f"{tau:.2f}" if tau is not None else "n/a",
            help="Chosen by the router's training run.",
        )
    st.caption(
        "The policy can only make routing stricter than the model's own τ, never looser."
        + (f" Policy version {policy.version}." if policy.version is not None else "")
    )
    rows = [
        {
            "Route": ROUTE_META[name].label if name in ROUTE_META else name,
            "May use the cloud": "yes" if rule.get("allow_cloud") else "no",
            "Must be masked": "yes" if rule.get("require_masking") else "no",
        }
        for name, rule in policy.routes.items()
    ]
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    if policy.hard_rules:
        st.markdown("**Hard rules**")
        for rule in policy.hard_rules:
            st.markdown(f"- if `{rule.get('if')}` → `{rule.get('then')}`")


def models_panel(models: Sequence[ModelVersion]) -> None:
    by_alias = {m.alias: m for m in models}
    with st.container(horizontal=True, key="model-cards"):
        for alias, role in (
            ("production", "Routes every customer message."),
            ("challenger", "Shadow only: predicts alongside, never acts on customers."),
        ):
            m = by_alias.get(alias)
            with st.container(key=f"model-{alias}", border=True):
                st.markdown(f"**{alias.capitalize()}**")
                if m is None:
                    st.caption("Not loaded.")
                    continue
                tau = f" · τ {m.tau:.2f}" if m.tau is not None else ""
                st.markdown(f"Version **{m.version}**{tau}")
                st.caption(role)
