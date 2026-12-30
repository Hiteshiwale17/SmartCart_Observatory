"""Page 10: Drift Radar — PSI monitoring, segment-mix shift, and labelled drift simulator."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from app_ui.components import RADAR_SWEEP_COMPONENT
from app_ui.state import (
    get_reduce_motion,
    get_theme_mode,
    load_configs,
    load_model_bundle,
    load_scored_customers,
    render_footer,
    render_page_header,
)

from smartcart.business.drift import evaluate_batch_drift, simulate_drifted_batch
from smartcart.features.engineering import build_features
from smartcart.models.clustering import predict_with_centroids
from smartcart.viz.charts import make_drift_radar_chart
from smartcart.viz.theme import get_theme_tokens


def main() -> None:
    theme = get_theme_mode()
    tokens = get_theme_tokens(theme)
    cfg, _ = load_configs()
    bundle = load_model_bundle()
    ref_df = load_scored_customers()

    render_page_header(
        "HAS ANYTHING CHANGED?",
        "Drift Radar",
        "Compare a new customer batch against training reference data using Population Stability Index (PSI) and segment-mix shifts.",
        """
        **PSI (Population Stability Index)** measures how far incoming feature distributions have moved:
        - `< 0.10` → **Stable**
        - `0.10 – 0.25` → **Moderate shift** (watch closely)
        - `≥ 0.25` → **Major drift** (investigate & consider retraining)

        Any simulated drift below is clearly labelled **SIMULATED**.
        """,
    )

    st.warning("**SIMULATED DRIFT MODE:** Sliders below generate a synthetic stressed batch from historical data for demonstration — not live traffic.")
    c1, c2, c3 = st.columns(3)
    inc_shift = c1.slider("Simulated Income shift (%)", -40, 60, 15, step=5)
    spd_shift = c2.slider("Simulated Spend shift (%)", -50, 80, -20, step=5)
    rec_shift = c3.slider("Simulated Recency shift (days)", -30, 40, 10, step=5)

    sim_raw = simulate_drifted_batch(
        ref_df,
        income_shift_pct=float(inc_shift),
        spend_shift_pct=float(spd_shift),
        recency_shift_days=float(rec_shift),
        sample_frac=0.5,
        seed=42,
    )
    sim_feat, _ = build_features(sim_raw, cfg, **bundle["thresholds"])
    cols = bundle["numeric_cols"] + bundle["categorical_cols"]
    X_sim = bundle["preprocessor"].transform(sim_feat[cols])
    X_sim_space = bundle["space_pca"].transform(X_sim) if bundle.get("space_pca") is not None else X_sim
    sim_segs, _, _ = predict_with_centroids(X_sim_space, bundle["centroids"], bundle["cluster_ids"])

    monitor_cols = [c for c in ["Income", "total_spend", "Recency", "MntWines", "MntMeatProducts", "total_purchases", "NumWebVisitsMonth", "age"] if c in ref_df.columns]
    report = evaluate_batch_drift(
        ref_df,
        sim_feat,
        monitor_cols,
        ref_segments=ref_df["segment"].to_numpy(dtype=int),
        new_segments=sim_segs,
    )

    status_label = {"stable": "STABLE", "moderate_shift": "MODERATE SHIFT", "major_drift": "MAJOR DRIFT"}[report["overall_status"]]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Overall Status", status_label)
    k2.metric("Max PSI", f"{report['max_psi']:.3f}")
    k3.metric("Mean PSI", f"{report['mean_psi']:.3f}")
    k4.metric("Major / Watch Features", f"{report['n_major']} / {report['n_moderate']}")

    l0, l1, l2 = st.columns([0.9, 1.2, 1.0])
    with l0:
        RADAR_SWEEP_COMPONENT(
            data={
                "status": report["overall_status"],
                "features": report["features"],
                "theme": theme,
                "reduceMotion": get_reduce_motion(),
            },
            key="drift_radar_sweep_v2",
        )
    with l1:
        st.plotly_chart(make_drift_radar_chart(report["features"], theme=theme), use_container_width=True)
    with l2:
        st.subheader("Segment-Mix Shift (Simulated vs Training)")
        mix_df = pd.DataFrame(report["segment_mix"])
        if not mix_df.empty:
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Training %", x=[f"Seg {s}" for s in mix_df["segment"]], y=mix_df["ref_pct"], marker_color=tokens["muted"]))
            fig.add_trace(go.Bar(name="Simulated batch %", x=[f"Seg {s}" for s in mix_df["segment"]], y=mix_df["new_pct"], marker_color=tokens["accent"]))
            fig.update_layout(
                barmode="group",
                template=tokens["plotly_template"],
                yaxis_title="% of customers",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=340,
            )
            st.plotly_chart(fig, use_container_width=True)

    st.dataframe(pd.DataFrame(report["features"]), use_container_width=True, hide_index=True)
    render_footer()


if __name__ == "__main__":
    main()
