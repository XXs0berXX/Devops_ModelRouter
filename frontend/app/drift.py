"""Admin > Drift: shows the latest Evidently drift report.

The report is made by monitoring/evidently/drift_report.py. On the VM a daily job
(deploy/scripts/drift.sh, .github/workflows/drift.yml) writes it to the drift-reports
volume, mounted here read-only at DRIFT_DIR. The frontend only reads files: it never
runs Evidently or touches the database.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from .config import get_settings

# Plain names for the compared columns.
COLUMN_LABELS = {
    "confidence": "Router confidence",
    "text_length": "Message length",
    "predicted_route": "Route chosen",
}
ROUTE_LABELS = {"slm": "SLM", "rag": "Bank docs", "llm": "Cloud LLM", "handoff": "Human agent"}
STATUS_TEXT = {
    "ok": "Report written",
    "no_data": "Nothing to compare yet",
    "error": "Last run failed",
}


@dataclass(frozen=True)
class DriftFiles:
    status: dict | None
    summary: dict | None
    html_path: Path | None


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load(folder: str | Path | None = None) -> DriftFiles:
    """Whatever the last drift job left in the folder (each file may be missing)."""
    root = Path(folder or get_settings().drift_dir)
    html = root / "drift_report.html"
    return DriftFiles(
        status=_read_json(root / "drift_status.json"),
        summary=_read_json(root / "drift_summary.json"),
        html_path=html if html.is_file() else None,
    )


def column_rows(summary: dict) -> list[dict]:
    rows = []
    for name, col in summary.get("columns", {}).items():
        rows.append(
            {
                "What": COLUMN_LABELS.get(name, name),
                "Drift": "Detected" if col.get("drifted") else "No",
                "Test": col.get("method", ""),
                "p-value": round(float(col.get("p_value", 1.0)), 4),
            }
        )
    return sorted(rows, key=lambda r: r["Drift"] != "Detected")


def route_rows(summary: dict) -> list[dict]:
    ref = summary.get("reference_stats", {}).get("route_share", {})
    cur = summary.get("current_stats", {}).get("route_share", {})
    return [
        {
            "Route": ROUTE_LABELS.get(r, r),
            "Training data": f"{ref.get(r, 0):.0%}",
            "Recent traffic": f"{cur.get(r, 0):.0%}",
        }
        for r in sorted(
            set(ref) | set(cur),
            key=lambda r: list(ROUTE_LABELS).index(r) if r in ROUTE_LABELS else 99,
        )
    ]


def verdict(summary: dict) -> str:
    drifted = summary.get("drifted_columns") or []
    if not drifted:
        return "No drift: recent traffic looks like the router's training data."
    names = ", ".join(COLUMN_LABELS.get(c, c).lower() for c in drifted)
    return f"Drift detected in {names}."


# ---------------------------------------------------------------- Streamlit part
def panel(files: DriftFiles, local_time) -> None:
    status, summary = files.status, files.summary
    if status is None and summary is None:
        st.html(
            '<div class="empty-note">No drift report yet. The daily drift job writes one '
            "here once the gateway's audit log has traffic.</div>"
        )
        return

    if status:
        label = STATUS_TEXT.get(status.get("status", ""), status.get("status", ""))
        line = f"**{label}** · last run {local_time(status.get('ran_at'))}"
        if status.get("status") == "error":
            st.error(f"{line}\n\n{status.get('message', '')}", icon=":material/error:")
        elif status.get("status") == "no_data":
            st.info(f"{line}\n\n{status.get('message', '')}", icon=":material/hourglass_top:")
        else:
            st.caption(line)

    if summary is None:
        return

    drifted = bool(summary.get("drift_detected"))
    (st.warning if drifted else st.success)(
        verdict(summary), icon=":material/warning:" if drifted else ":material/check_circle:"
    )
    source = summary.get("source", "")
    st.caption(
        f"Report from {local_time(summary.get('generated_at'))} · {source} · compared with "
        f"{summary.get('reference', 'the training reference')}. This explains drift; "
        "the router's own check (ml/detect.py) decides whether to retrain."
    )
    if source.startswith("synthetic"):
        st.caption("Synthetic traffic: a laptop demo, not real customers.")

    ref, cur = summary.get("reference_stats", {}), summary.get("current_stats", {})
    tau = summary.get("tau")
    with st.container(horizontal=True, key="drift-metrics"):
        st.metric(
            "Mean confidence",
            f"{cur.get('mean_confidence', 0):.2f}",
            delta=f"{cur.get('mean_confidence', 0) - ref.get('mean_confidence', 0):+.2f} "
            "vs training",
            delta_color="normal",
        )
        st.metric(
            f"Below threshold (τ {tau})" if tau is not None else "Below threshold",
            f"{cur.get('below_tau_rate', 0):.0%}",
            delta=f"{(cur.get('below_tau_rate', 0) - ref.get('below_tau_rate', 0)) * 100:+.0f} "
            "pts vs training",
            delta_color="inverse",
            help="Share of messages the router was unsure about. These go to a person.",
        )
        st.metric(
            "Median message length",
            f"{cur.get('median_text_length', 0):.0f} chars",
            delta=f"{cur.get('median_text_length', 0) - ref.get('median_text_length', 0):+.0f} "
            "vs training",
            delta_color="off",
        )
        st.metric("Messages compared", f"{cur.get('rows', 0)}", help="Text messages only.")

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Per column**")
        st.dataframe(column_rows(summary), hide_index=True, width="stretch")
        st.caption("p-value below 0.05 means the difference is unlikely to be chance.")
    with right:
        st.markdown("**Route mix**")
        st.dataframe(route_rows(summary), hide_index=True, width="stretch")

    if files.html_path is not None:
        html = files.html_path.read_text(encoding="utf-8")
        with st.container(horizontal=True, key="drift-actions"):
            st.download_button(
                "Download full report",
                html,
                file_name="rahbar-drift-report.html",
                mime="text/html",
                icon=":material/download:",
            )
            show = st.toggle("Show full report here", key="drift-show")
        if show:
            components.html(html, height=900, scrolling=True)
