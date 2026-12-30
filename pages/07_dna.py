"""Page 7: Customer DNA — Unique radial star glyph, side-by-side compare & lookalikes."""

from __future__ import annotations

import numpy as np
import streamlit as st
from app_ui.state import (
    get_theme_mode,
    load_arrays,
    load_scored_customers,
    render_footer,
    render_page_header,
)

from smartcart.viz.dna_glyph import make_customer_dna_svg
from smartcart.viz.theme import get_theme_tokens, segment_color, segment_marker_char

DNA_FEATURES = [
    ("Income", "Income"),
    ("Spend", "total_spend"),
    ("Wines", "MntWines"),
    ("Meat", "MntMeatProducts"),
    ("Purchases", "total_purchases"),
    ("Web", "NumWebVisitsMonth"),
    ("Deals", "NumDealsPurchases"),
    ("Recency", "Recency"),
]


def _norm_profile(row, mins: dict[str, float], maxs: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for label, col in DNA_FEATURES:
        if col in row.index:
            val = float(row[col])
            span = max(maxs[col] - mins[col], 1e-6)
            out[label] = float(np.clip((val - mins[col]) / span, 0.0, 1.0))
    return out


def main() -> None:
    theme = get_theme_mode()
    tokens = get_theme_tokens(theme)
    df = load_scored_customers()
    X_cluster, _ = load_arrays()

    render_page_header(
        "INDIVIDUAL FINGERPRINT",
        "Customer DNA",
        "Every customer gets a unique radial glyph scaled across 8 measured dimensions. Compare two customers side-by-side or discover nearest lookalikes.",
        """
        Each spoke in a **DNA glyph** runs from the dataset's 2nd percentile (inner ring) to the 98th percentile (outer ring).
        **Lookalikes** are the closest neighbours in the exact same feature space used by the clustering model.
        """,
    )

    mins = {col: float(df[col].quantile(0.02)) for _, col in DNA_FEATURES if col in df.columns}
    maxs = {col: float(df[col].quantile(0.98)) for _, col in DNA_FEATURES if col in df.columns}
    ids = df["ID"].astype(int).tolist()

    c1, c2 = st.columns(2)
    with c1:
        id_a = st.selectbox("Customer A", options=ids, index=0, key="dna_a")
    with c2:
        id_b = st.selectbox("Customer B (compare)", options=ids, index=min(1, len(ids) - 1), key="dna_b")

    idx_a = int(df.index[df["ID"] == id_a][0])
    idx_b = int(df.index[df["ID"] == id_b][0])
    row_a = df.iloc[idx_a]
    row_b = df.iloc[idx_b]

    col_a, col_b = st.columns(2)
    for col_ui, row, label in [(col_a, row_a, "A"), (col_b, row_b, "B")]:
        seg = int(row["segment"])
        color = segment_color(seg, theme)
        svg = make_customer_dna_svg(
            _norm_profile(row, mins, maxs),
            color,
            bg=tokens["bg"],
            text_color=tokens["muted"],
            size=270,
            title=f"#{int(row['ID'])} · {segment_marker_char(seg)} Seg {seg}",
        )
        with col_ui:
            st.markdown(f"<div style='text-align:center;'>{svg}</div>", unsafe_allow_html=True)
            st.caption(
                f"Customer {label}: Income **{row['Income']:,.0f}** · Spend **{row['total_spend']:,.0f}** · "
                f"Conf **{row['confidence']:.2f}** · Recency **{int(row['Recency'])}d**"
            )

    st.divider()
    st.subheader(f"Nearest Lookalikes to Customer #{id_a}")
    dists = np.linalg.norm(X_cluster - X_cluster[idx_a], axis=1)
    nearest = np.argsort(dists)[1:6]
    lk_cols = st.columns(5)
    for ui_col, n_idx in zip(lk_cols, nearest, strict=True):
        r = df.iloc[int(n_idx)]
        seg = int(r["segment"])
        color = segment_color(seg, theme)
        svg = make_customer_dna_svg(
            _norm_profile(r, mins, maxs),
            color,
            bg=tokens["bg"],
            text_color=tokens["muted"],
            size=145,
            title=f"#{int(r['ID'])}",
        )
        with ui_col:
            st.markdown(f"<div style='text-align:center;'>{svg}</div>", unsafe_allow_html=True)
            st.caption(f"Seg {seg} · dist `{dists[n_idx]:.2f}`  \nSpend `{r['total_spend']:,.0f}`")

    render_footer()


if __name__ == "__main__":
    main()
