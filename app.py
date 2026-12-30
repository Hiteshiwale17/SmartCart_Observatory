"""SmartCart Observatory — Entry point (navigation and theme shell only)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app_ui.state import (  # noqa: E402
    get_reduce_motion,
    get_theme_mode,
    inject_observatory_css,
    load_metrics,
)

st.set_page_config(
    page_title="SmartCart Observatory",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_sidebar_controls() -> None:
    st.sidebar.markdown(
        """
        <div style="padding:0.2rem 0 0.6rem 0;">
            <div style="font-family:'Space Grotesk',sans-serif; font-size:1.15rem; font-weight:700; letter-spacing:-0.02em;">
                ✦ SmartCart Observatory
            </div>
            <div style="font-size:0.74rem; color:#8E9AC0; margin-top:2px;">
                Customer Intelligence & Trust Lab
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.divider()
    theme_choice = st.sidebar.toggle(
        "Light observatory theme",
        value=(get_theme_mode() == "light"),
        key="theme_toggle_ui",
        help="Switch between deep-space Dark (default) and crisp Light mode.",
    )
    st.session_state["theme_mode"] = "light" if theme_choice else "dark"

    reduce = st.sidebar.toggle(
        "Reduce motion",
        value=get_reduce_motion(),
        key="reduce_motion_toggle",
        help="Disable morph and autoplay animations (also respects prefers-reduced-motion).",
    )
    st.session_state["reduce_motion"] = reduce

    # Compact model badge straight from artifacts
    try:
        m = load_metrics()
        sel = m["selected_model"]
        st.sidebar.divider()
        st.sidebar.caption(
            f"**Model:** `{sel['algorithm']}` (k={sel['k']})  \n"
            f"**Silhouette:** `{sel['silhouette']:.3f}`  \n"
            f"**Bootstrap ARI:** `{sel['bootstrap_ari_mean']:.3f}`  \n"
            f"**Records:** `{m['dataset']['cleaned_rows']:,}` cleaned  \n"
            f"**Snapshot:** up to `{m['dataset']['reference_date']}`"
        )
    except Exception:
        st.sidebar.warning("Artifacts missing — run `python scripts/train.py`.")


_render_sidebar_controls()
inject_observatory_css(get_theme_mode(), get_reduce_motion())

pages = {
    "Explore": [
        st.Page("pages/01_galaxy.py", title="Customer Galaxy", default=True),
        st.Page("pages/02_personas.py", title="Persona Cards"),
        st.Page("pages/03_what_if.py", title="What-If Studio"),
        st.Page("pages/07_dna.py", title="Customer DNA"),
    ],
    "Verify & Explain": [
        st.Page("pages/04_theatre.py", title="Clustering Theatre"),
        st.Page("pages/05_trust_lab.py", title="Trust Lab"),
        st.Page("pages/06_arena.py", title="Algorithm Arena"),
    ],
    "Act & Monitor": [
        st.Page("pages/08_war_room.py", title="Campaign War Room"),
        st.Page("pages/09_experiments.py", title="Experiment Designer"),
        st.Page("pages/10_drift.py", title="Drift Radar"),
    ],
    "Tools & Briefing": [
        st.Page("pages/11_ask.py", title="Ask SmartCart"),
        st.Page("pages/12_upload.py", title="Bring Your Own CSV"),
        st.Page("pages/14_report.py", title="Boardroom Report"),
        st.Page("pages/13_story.py", title="Story Mode (90s Tour)"),
    ],
}

pg = st.navigation(pages)
pg.run()
