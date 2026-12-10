"""The Rahbar Bank palette and the page-wide CSS.

The same colours are set for Streamlit's own widgets in .streamlit/config.toml.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

PAPER = "#F5F4F1"  # page background
SIDEBAR = "#FFFFFF"
SURFACE = "#FFFFFF"  # input, expanders, cards
INK = "#1E2130"  # body text (the reference navy)
SLATE = "#3D4A5E"  # user bubble
SAND = "#BC9A78"  # fills: dots, monogram, confidence bar
ACCENT = SLATE  # text accent (wordmark, chips): slate reads well on PAPER
MIST = "#5F6F76"  # secondary text (the reference grey-blue, darkened for contrast)

_CSS = Path(__file__).with_name("styles.css")


def inject_css() -> None:
    """Add the stylesheet. A style-only st.html takes no space on the page."""
    st.html(f"<style>{_CSS.read_text(encoding='utf-8')}</style>")
