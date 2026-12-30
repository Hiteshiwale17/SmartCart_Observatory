"""Page 5: Trust Lab — Stability heatmap, null test, model selection & Break My Model."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from app_ui.state import (
    get_theme_mode,
    load_arrays,
    load_metrics,
    load_scored_customers,
    render_footer,
    render_page_header,
)

from smartcart.models.stability import stress_test_model
from smartcart.viz.charts import make_coassignment_heatmap
from smartcart.viz.theme import get_theme_tokens, segment_color, segment_marker_char


def main() -> None:
    theme = get_theme_mode()
    tokens = get_theme_tokens(theme)
    metrics = load_metrics()
    X_cluster, _ = load_arrays()
    df = load_scored_customers()
    sel = metrics["selected_model"]
    stab = metrics["stability"]
    null_res = metrics["null_test"]

    render_page_header(
        "HOW SURE ARE WE?",
        "Trust Lab",
        "Inspect bootstrap stability, per-segment Jaccard meters, the column-shuffled null test, and stress-test the model live.",
        """
        Clustering algorithms **always** find groups — even in pure random noise! The Trust Lab proves how much structure is real:
        - **Bootstrap ARI** checks if customers stay together across repeated subsamples (0 = random, 1 = identical).
        - **Per-segment Jaccard** shows which constellations are rock-solid and which wobble.
        - **Null Test** shuffles each column independently (destroying relationships) and compares silhouette scores.
        - **Break My Model** lets you inject noise, drop a feature, or remove 20% of customers and watch ARI shift live.
        """,
    )

    # Plain-English honest status callout
    if null_res["beats_null"]:
        st.success(
            f"Null Test PASSED: real silhouette **{null_res['real_silhouette']:.3f}** beats shuffled data "
            f"(mean **{null_res['null_silhouette_mean']:.3f}**, p = **{null_res['p_value']:.3f}**)."
        )
    else:
        st.warning(
            f"Honest Caveat — Null Test did NOT clearly beat shuffled data: real silhouette **{null_res['real_silhouette']:.3f}** "
            f"vs shuffled mean **{null_res['null_silhouette_mean']:.3f}** (p = **{null_res['p_value']:.3f}**). "
            "Treat segments as soft, overlapping tendencies rather than hard natural boundaries."
        )

    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        st.plotly_chart(make_coassignment_heatmap(stab["coassignment_matrix"], theme=theme), use_container_width=True)
    with c2:
        st.subheader("Per-Segment Trust Meter (Jaccard)")
        for seg_str, info in stab["segment_jaccard"].items():
            seg_id = int(seg_str)
            mean_j = float(info["mean"])
            color = segment_color(seg_id, theme)
            badge = "Strong" if mean_j >= 0.75 else ("Moderate" if mean_j >= 0.60 else "Fragile")
            st.markdown(
                f"**{segment_marker_char(seg_id)} Segment {seg_id}** — `{mean_j:.3f}` "
                f"(95% CI `{info['ci_low']:.2f}`–`{info['ci_high']:.2f}`) · "
                f"<span style='color:{color}; font-weight:600;'>{badge}</span>",
                unsafe_allow_html=True,
            )
            st.progress(min(max(mean_j, 0.0), 1.0))

        st.markdown("**Null Test Distribution (Column-Permuted)**")
        fig_null = go.Figure()
        fig_null.add_trace(
            go.Histogram(x=null_res["null_runs"], nbinsx=8, name="Shuffled null", marker_color=tokens["muted"])
        )
        fig_null.add_vline(
            x=null_res["real_silhouette"],
            line_color=tokens["accent"],
            line_width=3,
            annotation_text=f"Real ({null_res['real_silhouette']:.3f})",
        )
        fig_null.update_layout(
            template=tokens["plotly_template"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=210,
            margin={"l": 20, "r": 20, "t": 20, "b": 30},
            showlegend=False,
        )
        st.plotly_chart(fig_null, use_container_width=True)

    st.divider()
    st.subheader("Break My Model (Live Stress Test)")
    b1, b2, b3 = st.columns([1.2, 1.2, 0.8])
    with b1:
        attack = st.selectbox(
            "Choose perturbation",
            ["Add Gaussian noise", "Drop one PCA/feature dimension", "Remove 20% of customers"],
        )
    with b2:
        noise_lvl = st.slider("Noise level (× std)", 0.1, 1.0, 0.35, step=0.05, disabled=(attack != "Add Gaussian noise"))
        drop_idx = st.slider(
            "Dimension index to drop",
            0,
            max(X_cluster.shape[1] - 1, 0),
            0,
            disabled=(attack != "Drop one PCA/feature dimension"),
        )
    with b3:
        run_break = st.button("Run stress test", type="primary", use_container_width=True)

    if run_break:
        mode_map = {
            "Add Gaussian noise": "add_noise",
            "Drop one PCA/feature dimension": "drop_feature",
            "Remove 20% of customers": "remove_20pct",
        }
        with st.spinner("Perturbing data and refitting model…"):
            res = stress_test_model(
                X_cluster,
                df["segment"].to_numpy(dtype=int),
                sel["algorithm"],
                int(sel["k"]),
                mode=mode_map[attack],
                noise_level=float(noise_lvl),
                drop_col_idx=int(drop_idx),
                seed=42,
            )
        st.metric("Survival ARI vs Original", f"{res['ari']:.3f}", res["description"])
        comp_df = pd.DataFrame(
            [
                {"Segment": f"Seg {s}", "Original Count": res["orig_sizes"][s], "After Perturbation": res["new_sizes"].get(s, 0)}
                for s in res["orig_sizes"]
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.divider()
    with st.expander("Full Model Selection Evidence (Scaling, PCA vs Full, Feature Ablation)"):
        st.markdown("**Scaling Mode Comparison (K-Means, k=4)**")
        st.dataframe(pd.DataFrame(metrics["scaling_comparison"]), use_container_width=True, hide_index=True)
        st.markdown("**Full Scaled Space vs PCA 90% (v1 Mismatch Audit)**")
        st.dataframe(pd.DataFrame(metrics["pca_comparison"]["comparison"]), use_container_width=True, hide_index=True)
        st.markdown("**Engineered Feature Ablation (kept when stability did not degrade)**")
        st.dataframe(pd.DataFrame(metrics["feature_ablation"]), use_container_width=True, hide_index=True)

    render_footer()


if __name__ == "__main__":
    main()
