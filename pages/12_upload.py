"""Page 12: Bring Your Own CSV — Session-only upload, schema mapping, quality report & scoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from app_ui.state import (
    load_configs,
    load_metrics,
    load_model_bundle,
    render_footer,
    render_page_header,
)

from smartcart.data.cleaning import clean_raw_data
from smartcart.features.engineering import build_features
from smartcart.models.clustering import predict_with_centroids

REQUIRED_COLS = ["Income", "Year_Birth", "MntWines", "MntMeatProducts", "MntFruits", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]


def main() -> None:
    cfg, _ = load_configs()
    metrics = load_metrics()
    bundle = load_model_bundle()
    max_mb = int(cfg["data"].get("max_upload_mb", 10))

    render_page_header(
        "SCORE YOUR OWN BATCH",
        "Bring Your Own CSV",
        "Upload a customer CSV for instant schema validation, quality reporting, and segment scoring. Kept in memory for this session only — never saved to disk.",
        f"""
        - Maximum file size: **{max_mb} MB**.
        - Supports tab- or comma-separated files.
        - **Privacy rule:** Uploaded rows stay strictly inside your Streamlit session state and are never written to disk or committed.
        - Scoring uses the **exact saved scikit-learn pipeline** and documented nearest-centroid rule (training agreement: **{bundle['centroid_agreement']:.1%}**).
        """,
    )

    up = st.file_uploader("Upload customer CSV (session only)", type=["csv"], key="byo_csv_upload")
    if up is None:
        st.info(
            "No CSV uploaded yet. Required numeric concepts: "
            + ", ".join(f"`{c}`" for c in REQUIRED_COLS)
            + ". Optional: `Education`, `Marital_Status`, `Kidhome`, `Teenhome`, `Recency`, `Dt_Customer`, `Num*Purchases`."
        )
        render_footer()
        return

    if up.size > max_mb * 1024 * 1024:
        st.error(f"File exceeds {max_mb} MB limit ({up.size / (1024 * 1024):.1f} MB).")
        render_footer()
        return

    try:
        sep = st.radio("Delimiter", ["Auto-detect", "Comma (,)", "Tab (\\t)"], horizontal=True)
        raw_bytes = up.getvalue()
        if sep == "Tab (\\t)":
            delim = "\t"
        elif sep == "Comma (,)":
            delim = ","
        else:
            first_line = raw_bytes.splitlines()[0].decode("utf-8", errors="replace") if raw_bytes else ""
            delim = "\t" if "\t" in first_line else ","
        import io

        df_up = pd.read_csv(io.BytesIO(raw_bytes), sep=delim)
        df_up.columns = [str(c).strip() for c in df_up.columns]
    except Exception as exc:
        st.error(f"Could not parse uploaded CSV: {exc}")
        render_footer()
        return

    st.success(f"Loaded **{len(df_up):,} rows × {df_up.shape[1]} columns** in memory (never saved).")

    # Schema mapping helper for missing names
    st.subheader("Column Mapping")
    mapped = df_up.copy()
    missing_req = [c for c in REQUIRED_COLS if c not in mapped.columns]
    if missing_req:
        st.warning(f"Map missing required columns below: {missing_req}")
        options = ["(skip / use 0)"] + list(df_up.columns)
        for req in missing_req:
            choice = st.selectbox(f"Map `{req}` from:", options=options, key=f"map_{req}")
            if choice != "(skip / use 0)":
                mapped[req] = df_up[choice]
            else:
                mapped[req] = 0.0

    # Safe defaults for optional columns so pipeline stays intact
    if "ID" not in mapped.columns:
        mapped["ID"] = range(1, len(mapped) + 1)
    for opt_num in ["Kidhome", "Teenhome", "Recency", "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth"]:
        if opt_num not in mapped.columns:
            mapped[opt_num] = 0
    for opt_cat, val in [("Education", "Graduation"), ("Marital_Status", "Married")]:
        if opt_cat not in mapped.columns:
            mapped[opt_cat] = val

    if st.button("Validate & Score Batch", type="primary"):
        clean_up, report = clean_raw_data(
            mapped,
            cfg,
            is_training=False,
            reference_date_override=metrics["dataset"]["reference_date"],
            filter_outliers=False,
        )
        feat_up, _ = build_features(clean_up, cfg, **bundle["thresholds"])
        cols = bundle["numeric_cols"] + bundle["categorical_cols"]
        X_up = bundle["preprocessor"].transform(feat_up[cols])
        X_space = bundle["space_pca"].transform(X_up) if bundle.get("space_pca") is not None else X_up
        preds, second, margin = predict_with_centroids(X_space, bundle["centroids"], bundle["cluster_ids"])

        scored = df_up.copy()
        scored["predicted_segment"] = preds
        scored["second_segment"] = second
        scored["confidence_margin"] = margin.round(3)

        q1, q2, q3 = st.columns(3)
        q1.metric("Rows Scored", f"{len(scored):,}")
        q2.metric("Missing Income", f"{report.missing_income_before_impute:,}")
        q3.metric("Non-ID Duplicates", f"{report.duplicates_excl_id:,}")

        st.bar_chart(scored["predicted_segment"].value_counts().sort_index())
        st.dataframe(scored.head(50), use_container_width=True, hide_index=True)
        st.download_button(
            "Download scored CSV",
            data=scored.to_csv(index=False).encode("utf-8"),
            file_name="smartcart_scored_batch.csv",
            mime="text/csv",
        )

    render_footer()


if __name__ == "__main__":
    main()
