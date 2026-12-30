"""Page 1: Customer Galaxy — Interactive 3D star field of customer segments."""

from __future__ import annotations

import numpy as np
import streamlit as st
from app_ui.components import GALAXY_THREE_COMPONENT
from app_ui.state import (
    get_reduce_motion,
    get_theme_mode,
    load_metrics,
    load_model_bundle,
    load_scored_customers,
    render_footer,
    render_page_header,
)

from smartcart.models.explain import explain_single_customer
from smartcart.viz.charts import make_galaxy_plotly_3d, make_shap_drivers_chart
from smartcart.viz.theme import segment_color, segment_marker_char


def _prepare_galaxy_points(df, theme: str, max_points: int = 1200) -> tuple[list[dict], bool]:
    """Normalise PCA 3D coords to [-1.5, 1.5] and optionally sample for crisp 60fps rendering."""
    downsampled = False
    view_df = df
    if len(df) > max_points:
        view_df = df.sample(n=max_points, random_state=42)
        downsampled = True

    pts: list[dict] = []
    for col in ("pca_x", "pca_y", "pca_z"):
        vals = view_df[col].to_numpy(dtype=float)
        span = max(float(np.quantile(np.abs(vals), 0.98)), 1e-6)
        view_df = view_df.copy()
        view_df[f"n_{col}"] = np.clip(vals / span, -1.6, 1.6)

    for row in view_df.itertuples():
        sz = float(np.clip(np.sqrt(max(row.total_spend, 0.0)) * 0.14 + 2.4, 2.4, 7.6))
        pts.append(
            {
                "id": int(row.ID),
                "seg": int(row.segment),
                "nx": round(float(row.n_pca_x), 4),
                "ny": round(float(row.n_pca_y), 4),
                "nz": round(float(row.n_pca_z), 4),
                "size": round(sz, 2),
                "conf": round(float(row.confidence), 3),
                "color": segment_color(int(row.segment), theme),
                "spend": f"{row.total_spend:,.0f}",
                "income": f"{row.Income:,.0f}",
                "highlight": False,
            }
        )
    return pts, downsampled


def main() -> None:
    theme = get_theme_mode()
    reduce = get_reduce_motion()
    metrics = load_metrics()
    df = load_scored_customers()
    bundle = load_model_bundle()

    sel = metrics["selected_model"]
    pca3 = metrics["pca_3d"]
    v1, v2, v3 = [v * 100 for v in pca3["explained_variance_ratio"]]

    render_page_header(
        "HERO EXPLORER · 3D PROJECTION",
        "Customer Galaxy",
        "Every customer is a star, every segment is a constellation. Colour = segment · Size = spending · Brightness = bootstrap confidence.",
        f"""
        You are viewing **{len(df):,} retail / omnichannel customers** projected onto the top 3 PCA axes,
        which capture **{pca3['total_explained_variance']*100:.1f}%** of total variance
        (PC1: {v1:.1f}%, PC2: {v2:.1f}%, PC3: {v3:.1f}%).

        - **Important:** Distances on screen are a **3D projection** of a higher-dimensional feature space — two stars that look close here may be separated on another axis.
        - **Brightness** shows bootstrap co-assignment confidence: dimmer stars sit near boundaries ("fence-sitters").
        - Switch between **All one crowd** and **Segmented** to watch the model organise the galaxy.
        """,
    )

    # Top KPI strip — every number straight from metrics.json
    st.markdown(
        f"""
        <div class="obs-metric-strip">
            <div class="obs-kpi">
                <div class="obs-kpi-label">Customers</div>
                <div class="obs-kpi-value">{len(df):,}</div>
                <div class="obs-kpi-sub">from {metrics['dataset']['raw_rows']:,} raw rows</div>
            </div>
            <div class="obs-kpi">
                <div class="obs-kpi-label">Selected Model</div>
                <div class="obs-kpi-value">{sel['algorithm'].upper()} (k={sel['k']})</div>
                <div class="obs-kpi-sub">{sel['scaling_mode']} · {sel['space']}</div>
            </div>
            <div class="obs-kpi">
                <div class="obs-kpi-label">Silhouette</div>
                <div class="obs-kpi-value">{sel['silhouette']:.3f}</div>
                <div class="obs-kpi-sub">null mean: {metrics['null_test']['null_silhouette_mean']:.3f}</div>
            </div>
            <div class="obs-kpi">
                <div class="obs-kpi-label">Bootstrap ARI</div>
                <div class="obs-kpi-value">{sel['bootstrap_ari_mean']:.3f}</div>
                <div class="obs-kpi-sub">95% CI {sel['bootstrap_ari_ci_low']:.2f}–{sel['bootstrap_ari_ci_high']:.2f}</div>
            </div>
            <div class="obs-kpi">
                <div class="obs-kpi-label">Fence-Sitters</div>
                <div class="obs-kpi-value">{sel['fence_sitter_pct']:.1f}%</div>
                <div class="obs-kpi-sub">{sel['fence_sitter_count']} customers &lt; {sel['fence_sitter_threshold']:.2f} conf</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns([1.25, 1.35, 1.85, 0.95])
    with c1:
        view_mode = st.radio(
            "Constellation morph",
            ["Segmented", "All one crowd"],
            horizontal=True,
            key="galaxy_morph_mode",
        )
    with c2:
        renderer = st.radio(
            "Renderer",
            ["Interactive Canvas (v2)", "Plotly 3D Fallback"],
            horizontal=True,
            key="galaxy_renderer",
        )
    with c3:
        seg_filter = st.multiselect(
            "Filter segments",
            options=sorted(int(s) for s in df["segment"].unique()),
            default=sorted(int(s) for s in df["segment"].unique()),
            format_func=lambda s: f"{segment_marker_char(s)} Seg {s}",
        )
    with c4:
        fence_only = st.toggle("Fence-sitters only", value=False, key="galaxy_fence_only")

    filtered = df[df["segment"].isin(seg_filter)].copy() if seg_filter else df.iloc[:0].copy()
    if fence_only:
        filtered = filtered[filtered["is_fence_sitter"]]

    if filtered.empty:
        st.info("No customers match the current filter. Select at least one segment or turn off 'Fence-sitters only'.")
        render_footer()
        return

    segmented_flag = view_mode == "Segmented"
    if renderer == "Interactive Canvas (v2)":
        pts, downsampled = _prepare_galaxy_points(filtered, theme, max_points=1200)
        if downsampled:
            st.caption(
                f"Showing a seeded sample of 1,200 of {len(filtered):,} customers for smooth 60 fps canvas animation. "
                "Switch to Plotly 3D Fallback to view every point."
            )

        def _on_star_click() -> None:
            pass

        ev = GALAXY_THREE_COMPONENT(
            data={
                "points": pts,
                "theme": theme,
                "segmented": segmented_flag,
                "reduceMotion": reduce,
            },
            key="hero_galaxy_v2",
            on_selected_id_change=_on_star_click,
        )
        clicked_id = getattr(ev, "selected_id", None) if ev is not None else None
        if clicked_id is not None:
            st.session_state["selected_customer_id"] = int(clicked_id)
    else:
        fig = make_galaxy_plotly_3d(filtered, pca3["explained_variance_ratio"], theme=theme, segmented=segmented_flag)
        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"3D PCA projection variance explained: PC1 **{v1:.1f}%** · PC2 **{v2:.1f}%** · PC3 **{v3:.1f}%** "
        f"(total **{pca3['total_explained_variance']*100:.1f}%**). Distances are a projection, not exact full-space distances."
    )

    # Legend with colour + shape + persona name
    legend_html = " ".join(
        f'<span class="obs-badge" style="border-color:{segment_color(p["segment_id"], theme)};">'
        f'<span style="color:{segment_color(p["segment_id"], theme)};">{segment_marker_char(p["segment_id"])}</span> '
        f'Seg {p["segment_id"]}: {p["name"]} ({p["share_pct"]:.1f}%)</span>'
        for p in metrics["personas"]
    )
    st.markdown(legend_html, unsafe_allow_html=True)

    # Customer inspector panel (updated by clicking a star or selecting ID)
    st.divider()
    st.subheader("Inspect a Customer Star")
    id_options = filtered["ID"].astype(int).tolist()
    default_id = int(st.session_state.get("selected_customer_id", id_options[0]))
    if default_id not in id_options:
        default_id = id_options[0]
    chosen_id = st.selectbox(
        "Click a star above or pick a customer ID",
        options=id_options,
        index=id_options.index(default_id),
        key="galaxy_customer_picker",
    )
    row = df[df["ID"] == chosen_id].iloc[0]
    col_info, col_shap = st.columns([1.0, 1.4])
    with col_info:
        seg_id = int(row["segment"])
        st.markdown(
            f"""
            <div class="obs-card">
                <div class="obs-kicker">CUSTOMER #{int(row['ID'])}</div>
                <h3 style="margin:0.1rem 0;">{segment_marker_char(seg_id)} Segment {seg_id}</h3>
                <div class="obs-muted">Confidence: <strong>{row['confidence']:.3f}</strong>
                    {'· ⚠ Fence-sitter' if row['is_fence_sitter'] else '· Stable assignment'}
                    (2nd closest: Seg {int(row['second_segment'])})</div>
                <hr style="border-color:var(--obs-border); margin:0.65rem 0;" />
                <div style="font-size:0.88rem; line-height:1.7;">
                    <strong>Income:</strong> {row['Income']:,.0f}<br/>
                    <strong>Total spend:</strong> {row['total_spend']:,.0f}<br/>
                    <strong>Purchases (Web/Cat/Store):</strong> {int(row['NumWebPurchases'])} / {int(row['NumCatalogPurchases'])} / {int(row['NumStorePurchases'])}<br/>
                    <strong>Recency:</strong> {int(row['Recency'])} days · <strong>Children:</strong> {int(row['total_children'])}<br/>
                    <strong>Historical response:</strong> {'Yes' if int(row.get('Response', 0)) == 1 else 'No'} (profiling only)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_shap:
        drivers = explain_single_customer(
            bundle["surrogate"],
            {k: float(row[k]) for k in bundle["surrogate"]["feature_names"] if k in row.index},
            target_segment=seg_id,
            top_n=6,
        )
        st.plotly_chart(make_shap_drivers_chart(drivers, theme=theme), use_container_width=True)
        st.caption(bundle["surrogate"]["disclaimer"])

    render_footer()


if __name__ == "__main__":
    main()
