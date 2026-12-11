"""Admin: the audit log, the routing policy, the loaded router models and drift."""

import streamlit as st
from app import console, drift
from app.gateway import GatewayError, NotAvailable
from app.models import ROUTES
from app.ui import gateway

console.page_header("Admin", "Audit log, routing policy, router models and drift.")

audit_tab, policy_tab, models_tab, drift_tab = st.tabs(["Audit log", "Policy", "Models", "Drift"])

with audit_tab:
    with st.container(horizontal=True, vertical_alignment="bottom", key="audit-filters"):
        route = st.selectbox("Route", ["All", *ROUTES], key="f-route")
        masked = st.segmented_control(
            "Masking", ["All", "Masked", "Not masked"], default="All", key="f-masked"
        )
        day = st.date_input("Since", value=None, key="f-since", format="DD/MM/YYYY")
    try:
        rows = gateway().audit(
            route=None if route == "All" else route,
            masked={"Masked": True, "Not masked": False}.get(masked or "All"),
            since=console.since_iso(day),
            limit=1000,
        )
    except NotAvailable as e:
        console.waiting(e)
    except GatewayError as e:
        st.error(str(e), icon=":material/error:")
    else:
        with st.container(horizontal=True, key="audit-summary"):
            for label, value in console.audit_summary(rows).items():
                st.metric(label, value)
        table = [
            {
                "Time": console.local_time(r.created_at),
                "Customer": r.customer_id or "",
                "Route": r.route,
                "Confidence": r.confidence,
                "Masked": r.masked,
                "Message (masked)": r.message_text or "",
                "Model": r.model or "",
                "Latency ms": r.latency_ms,
                "Message id": r.message_id,
            }
            for r in rows
        ]
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            row_height=42,
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0.0, max_value=1.0, format="percent"
                ),
                "Masked": st.column_config.CheckboxColumn("Masked"),
                "Message (masked)": st.column_config.TextColumn(width="large"),
            },
        )
        st.download_button(
            "Download CSV",
            console.audit_csv(rows),
            file_name="rahbar-audit.csv",
            mime="text/csv",
            icon=":material/download:",
            disabled=not rows,
        )

with policy_tab:
    try:
        policy = gateway().policy()
    except NotAvailable as e:
        console.waiting(e)
    except GatewayError as e:
        st.error(str(e), icon=":material/error:")
    else:
        try:
            tau = console.production_tau(gateway().models())
        except GatewayError:
            tau = None
        console.policy_panel(policy, tau)

with models_tab:
    try:
        models = gateway().models()
    except NotAvailable as e:
        console.waiting(e)
    except GatewayError as e:
        st.error(str(e), icon=":material/error:")
    else:
        console.models_panel(models)

with drift_tab:
    drift.panel(drift.load(), console.local_time)
