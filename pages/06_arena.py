"""Page 6: Algorithm Arena — Side-by-side comparison, Sankey flow, and disagreements."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from app_ui.state import (
    get_theme_mode,
    load_metrics,
    load_scored_customers,
    render_footer,
    render_page_header,
)
from sklearn.metrics import adjusted_rand_score

from smartcart.viz.charts import make_arena_sankey
from smartcart.viz.theme import get_theme_tokens, segment_color


def main() -> None:
    theme = get_theme_mode()
    tokens = get_theme_tokens(theme)
    metrics = load_metrics()
    df = load_scored_customers()
    sel = metrics["selected_model"]

    render_page_header(
        "ALGORITHM COMPARISON",
        "Algorithm Arena",
        "Compare K-Means, Agglomerative (Ward), Gaussian Mixture, and HDBSCAN across k = 2..10, and inspect where algorithms disagree.",
        """
        Different clustering algorithms make different geometric assumptions:
        - **K-Means** prefers spherical equal-sized clusters.
        - **Agglomerative (Ward)** builds a bottom-up hierarchy minimizing variance.
        - **Gaussian Mixture (GMM)** fits elliptical soft-probability blobs.
        - **HDBSCAN** finds dense regions and marks sparse points as noise (`-1`).

        The **Sankey diagram** aligns cluster IDs using Hungarian matching so you can trace real customer movement between methods.
        """,
    )

    cmp_df = pd.DataFrame(metrics["algorithm_comparison"])
    fig = go.Figure()
    for i, algo in enumerate(["kmeans", "agglomerative", "gmm"]):
        sub = cmp_df[cmp_df["algorithm"] == algo].sort_values("k")
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["k"],
                y=sub["silhouette"],
                mode="lines+markers",
                name=algo.upper(),
                line={"color": segment_color(i, theme), "width": 2.6},
            )
        )
    fig.add_vline(x=sel["k"], line_dash="dash", line_color=tokens["warning"], annotation_text=f"Chosen k={sel['k']}")
    fig.update_layout(
        template=tokens["plotly_template"],
        title="Silhouette Score by k (higher is cleaner separation)",
        xaxis_title="Number of clusters (k)",
        yaxis_title="Silhouette score",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=340,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Sankey between any pair of algorithms at chosen k
    c1, c2 = st.columns(2)
    with c1:
        left = st.selectbox("Left algorithm", ["kmeans", "agglomerative", "gmm"], index=0)
    with c2:
        right = st.selectbox("Right algorithm", ["kmeans", "agglomerative", "gmm"], index=2)

    if left != right:
        ari = adjusted_rand_score(df[f"algo_{left}"], df[f"algo_{right}"])
        st.caption(f"Agreement between **{left.upper()}** and **{right.upper()}** at k={sel['k']}: **ARI = {ari:.3f}**")
        st.plotly_chart(make_arena_sankey(df, left, right, theme=theme), use_container_width=True)

        disagree = df[df[f"algo_{left}"] != df[f"algo_{right}"]].copy()
        st.subheader(f"Disagreement Customers ({len(disagree):,} / {len(df):,})")
        if disagree.empty:
            st.success("Both algorithms agree on every customer!")
        else:
            show_cols = [
                c
                for c in ["ID", "Income", "total_spend", "total_purchases", "confidence", f"algo_{left}", f"algo_{right}"]
                if c in disagree.columns
            ]
            st.dataframe(disagree[show_cols].head(50), use_container_width=True, hide_index=True)
    else:
        st.info("Select two different algorithms to compare customer flows.")

    with st.expander("Full Raw Comparison Table (including HDBSCAN noise share)"):
        st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    render_footer()


if __name__ == "__main__":
    main()
