"""Page 14: Boardroom Report — One-click PDF export + manifest provenance viewer."""

from __future__ import annotations

import streamlit as st
from app_ui.state import (
    load_cleaning_report,
    load_manifest,
    load_metrics,
    render_footer,
    render_page_header,
)

from smartcart.viz.pdf_report import build_boardroom_pdf


def main() -> None:
    metrics = load_metrics()
    clean_rep = load_cleaning_report()
    manifest = load_manifest()

    render_page_header(
        "EXECUTIVE BRIEFING",
        "Boardroom Report",
        "Download a clean PDF summarising segments, trust scores, response-model benchmarks, cleaning audit, and honest limitations.",
        "Every number inside the generated PDF is read straight from `artifacts/metrics.json` and `artifacts/cleaning_report.json` — zero hardcoded metrics.",
    )

    pdf_bytes = build_boardroom_pdf(metrics, clean_rep)
    st.download_button(
        "Download Boardroom Report (PDF)",
        data=pdf_bytes,
        file_name="smartcart_observatory_report.pdf",
        mime="application/pdf",
        type="primary",
    )
    st.caption(f"Generated in memory using pure-Python `fpdf2` ({len(pdf_bytes) / 1024:.1f} KB).")

    st.divider()
    st.subheader("Reproducibility Manifest (`artifacts/manifest.json`)")
    st.json(manifest)

    render_footer()


if __name__ == "__main__":
    main()
