"""Page 3: What-If Studio — Live customer simulator, drivers & behavioural counterfactuals."""

from __future__ import annotations

import streamlit as st
from app_ui.state import (
    get_theme_mode,
    load_configs,
    load_metrics,
    load_model_bundle,
    load_scored_customers,
    load_whatif_pca_projector,
    render_footer,
    render_page_header,
    score_single_customer,
)

from smartcart.models.explain import explain_single_customer, find_behavioural_counterfactual
from smartcart.viz.charts import make_galaxy_plotly_3d, make_shap_drivers_chart
from smartcart.viz.theme import segment_color, segment_marker_char


def main() -> None:
    theme = get_theme_mode()
    cfg, _ = load_configs()
    metrics = load_metrics()
    bundle = load_model_bundle()
    df = load_scored_customers()

    render_page_header(
        "WHY IS THIS CUSTOMER HERE?",
        "What-If Studio",
        "Adjust a hypothetical customer profile using the exact saved preprocessing pipeline. Inspect confidence, SHAP drivers, and smallest behavioural change.",
        """
        Every slider feeds directly into the **saved scikit-learn Pipeline / ColumnTransformer** built by `scripts/train.py`.
        - **Out-of-range warnings** fire whenever you push a feature beyond the training dataset's min/max.
        - The **counterfactual finder** adjusts *only* behavioural features (spending, web visits, recency, purchases) — never fixed traits like age, education, or children.
        - **Honesty rule:** All explanations and counterfactuals describe **model behaviour**, not causal advice.
        """,
    )

    ref_date = metrics["dataset"]["reference_date"]
    ref_year = int(metrics["dataset"]["reference_year"])

    col_in, col_out = st.columns([1.05, 1.35])
    with col_in:
        st.subheader("Configure Hypothetical Customer")
        income = st.slider("Annual Income", 5000, 160000, 52000, step=1000)
        age = st.slider("Age (in reference year 2014)", 18, 90, 44)
        education = st.selectbox("Education", ["Graduation", "Master", "PhD", "Basic"])
        marital = st.selectbox("Marital Status", ["Married", "Together", "Single", "Divorced", "Widow"])
        kids = st.slider("Kids at home", 0, 3, 1)
        teens = st.slider("Teens at home", 0, 3, 0)
        st.markdown("**Product Spending (2-year window)**")
        wines = st.slider("Wines", 0, 1500, 260, step=10)
        meat = st.slider("Meat", 0, 1500, 140, step=10)
        fruits = st.slider("Fruits", 0, 200, 24, step=2)
        fish = st.slider("Fish", 0, 260, 30, step=2)
        sweet = st.slider("Sweets", 0, 260, 20, step=2)
        gold = st.slider("Gold", 0, 360, 40, step=5)
        st.markdown("**Omnichannel Activity**")
        recency = st.slider("Days since last purchase (Recency)", 0, 100, 35)
        web_p = st.slider("Web purchases", 0, 25, 4)
        cat_p = st.slider("Catalog purchases", 0, 25, 2)
        store_p = st.slider("Store purchases", 0, 15, 5)
        deals_p = st.slider("Deals purchases", 0, 15, 2)
        web_v = st.slider("Web visits / month", 0, 20, 5)

    raw_input = {
        "ID": 999999,
        "Year_Birth": ref_year - age,
        "Education": education,
        "Marital_Status": marital,
        "Income": float(income),
        "Kidhome": int(kids),
        "Teenhome": int(teens),
        "Dt_Customer": "01-01-2013",
        "Recency": int(recency),
        "MntWines": int(wines),
        "MntFruits": int(fruits),
        "MntMeatProducts": int(meat),
        "MntFishProducts": int(fish),
        "MntSweetProducts": int(sweet),
        "MntGoldProds": int(gold),
        "NumDealsPurchases": int(deals_p),
        "NumWebPurchases": int(web_p),
        "NumCatalogPurchases": int(cat_p),
        "NumStorePurchases": int(store_p),
        "NumWebVisitsMonth": int(web_v),
        "_reference_date": ref_date,
    }

    res = score_single_customer(raw_input, bundle, cfg)
    seg_id = res["segment"]
    persona = next((p for p in metrics["personas"] if p["segment_id"] == seg_id), None)
    color = segment_color(seg_id, theme)

    with col_out:
        st.markdown(
            f"""
            <div class="obs-card" style="border-left:4px solid {color}; margin-bottom:0.8rem;">
                <div class="obs-kicker" style="color:{color};">LIVE MODEL ASSIGNMENT</div>
                <h2 style="margin:0.15rem 0;">{segment_marker_char(seg_id)} Segment {seg_id}: {persona['name'] if persona else ''}</h2>
                <div class="obs-muted">
                    Nearest-centroid confidence margin: <strong>{res['confidence_margin']:.3f}</strong> ·
                    2nd closest: <strong>Segment {res['second_segment']}</strong> ·
                    Total spend: <strong>{res['features']['total_spend']:,.0f}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if res["warnings"]:
            warn_lines = ", ".join(
                f"`{w['feature']}={w['value']}` (train {w['train_min']}–{w['train_max']})"
                for w in res["warnings"]
            )
            st.warning(f"Outside training range: {warn_lines}. Extrapolated predictions may be unreliable.")

        # Project hypothetical customer star into the cached 3D Galaxy constellation
        proj = load_whatif_pca_projector()
        import pandas as pd

        sample_idx = df.sample(n=min(550, len(df)), random_state=42).index
        feat_row = {c: res["features"].get(c, 0.0) for c in proj["raw_cols"]}
        X_pt = bundle["preprocessor"].transform(pd.DataFrame([feat_row]))
        pt_3d = proj["pca"].transform(X_pt)[0]
        plot_df = df.loc[sample_idx].copy()
        plot_df["pca_x"] = proj["ref_3d"][sample_idx, 0]
        plot_df["pca_y"] = proj["ref_3d"][sample_idx, 1]
        plot_df["pca_z"] = proj["ref_3d"][sample_idx, 2]
        with st.expander("★ See your customer star inside the 3D Constellation", expanded=True):
            fig_fly = make_galaxy_plotly_3d(
                plot_df,
                proj["var_ratio"],
                theme=theme,
                segmented=True,
                highlight_point=(float(pt_3d[0]), float(pt_3d[1]), float(pt_3d[2])),
            )
            fig_fly.update_layout(height=360)
            st.plotly_chart(fig_fly, use_container_width=True)

        # SHAP drivers from surrogate tree
        drivers = explain_single_customer(
            bundle["surrogate"],
            {k: float(res["features"].get(k, 0.0)) for k in bundle["surrogate"]["feature_names"]},
            target_segment=seg_id,
            top_n=6,
        )
        st.plotly_chart(make_shap_drivers_chart(drivers, theme=theme), use_container_width=True)
        st.caption(bundle["surrogate"]["disclaimer"])

        # Counterfactual explorer (strictly behavioural features!)
        st.divider()
        st.subheader("Move to Another Segment (Behavioural Only)")
        other_segs = [p["segment_id"] for p in metrics["personas"] if p["segment_id"] != seg_id]
        if other_segs:
            target_seg = st.selectbox(
                "Target constellation",
                options=other_segs,
                format_func=lambda s: f"{segment_marker_char(s)} Segment {s}",
            )
            if st.button("Find smallest behavioural change", key="whatif_cf_btn"):
                editable = {
                    "MntWines": (0.0, float(df["MntWines"].quantile(0.95))),
                    "MntMeatProducts": (0.0, float(df["MntMeatProducts"].quantile(0.95))),
                    "NumWebPurchases": (0.0, float(df["NumWebPurchases"].quantile(0.95))),
                    "NumCatalogPurchases": (0.0, float(df["NumCatalogPurchases"].quantile(0.95))),
                    "NumStorePurchases": (0.0, float(df["NumStorePurchases"].quantile(0.95))),
                    "NumWebVisitsMonth": (0.0, float(df["NumWebVisitsMonth"].quantile(0.95))),
                    "Recency": (0.0, 99.0),
                }

                def _predict_variant(variant: dict) -> int:
                    r_copy = dict(raw_input)
                    for k, v in variant.items():
                        r_copy[k] = v
                    return score_single_customer(r_copy, bundle, cfg)["segment"]

                cf = find_behavioural_counterfactual(
                    _predict_variant,
                    {k: float(raw_input[k]) for k in editable},
                    int(target_seg),
                    editable,
                    n_steps=10,
                )
                if cf and cf.get("changes"):
                    st.success(f"Smallest 1–2 behavioural change found to reach Segment {target_seg}:")
                    for ch in cf["changes"]:
                        st.markdown(f"- **{ch['feature']}**: `{ch['from']:.0f}` → **`{ch['to']:.0f}`** (`{ch['delta']:+.0f}`)")
                    st.caption(cf["disclaimer"])
                else:
                    st.info(
                        "No 1- or 2-feature behavioural tweak alone crossed into that segment. "
                        "Larger combined shifts across spend & income may be required."
                    )
        st.caption(
            f"Note: New customers are assigned by the documented nearest-centroid rule "
            f"(agreement with final training labels: **{bundle['centroid_agreement']:.1%}**)."
        )

    render_footer()


if __name__ == "__main__":
    main()
