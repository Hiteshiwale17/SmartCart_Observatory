"""Page 9: Experiment Designer — Sample size/power, split generator & results analyser."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from app_ui.state import load_scored_customers, render_footer, render_page_header

from smartcart.business.experiment import (
    analyze_experiment_outcomes,
    calculate_sample_size,
    make_treatment_holdout_split,
)


def main() -> None:
    df = load_scored_customers()
    render_page_header(
        "TEST BEFORE YOU SCALE",
        "Experiment Designer",
        "Plan an honest A/B test with a power calculator, reproducible stratified treatment/holdout split, and outcome significance analyser.",
        """
        Because historical segmentation data cannot prove causation, you validate any campaign idea with a **randomised holdout test**:
        1. Estimate how many customers you need to detect a realistic relative lift.
        2. Download a reproducible **treatment vs. holdout** target list (stratified by segment).
        3. Upload the resulting outcomes CSV to run a two-proportion z-test with 95% confidence intervals.
        """,
    )

    tab_pow, tab_split, tab_ana = st.tabs(["1. Power Calculator", "2. Treatment / Holdout Split", "3. Results Analyser"])

    with tab_pow:
        c1, c2, c3, c4 = st.columns(4)
        base = c1.number_input("Baseline response rate (assumption)", 0.01, 0.80, 0.15, step=0.01)
        mde = c2.number_input("Min detectable rel. lift % (assumption)", 5.0, 200.0, 25.0, step=5.0)
        alpha = c3.selectbox("Significance (alpha)", [0.05, 0.01, 0.10], index=0)
        power = c4.selectbox("Statistical power", [0.80, 0.90], index=0)
        try:
            res = calculate_sample_size(float(base), float(mde), alpha=float(alpha), power=float(power))
            k1, k2, k3 = st.columns(3)
            k1.metric("Per Arm Needed", f"{res['n_per_arm']:,}")
            k2.metric("Total Sample Needed", f"{res['total_sample_needed']:,}")
            k3.metric("Target Rate", f"{res['target_rate']*100:.1f}%", f"+{res['absolute_lift_pp']:.2f} pp")
            if res["total_sample_needed"] > len(df):
                st.warning(
                    f"Required sample ({res['total_sample_needed']:,}) exceeds the current dataset ({len(df):,}). "
                    "Consider testing a larger effect size or pooling more customers before running."
                )
        except ValueError as exc:
            st.error(str(exc))

    with tab_split:
        s1, s2 = st.columns(2)
        hold_frac = s1.slider("Holdout fraction", 0.10, 0.50, 0.20, step=0.05)
        seed = s2.number_input("Random seed", 1, 99999, 42, step=1)
        segs = sorted(int(s) for s in df["segment"].unique())
        chosen = st.multiselect("Segments to include", options=segs, default=segs)
        pool = df[df["segment"].isin(chosen)][["ID", "segment", "Income", "total_spend", "confidence"]].copy()
        if pool.empty:
            st.info("Select at least one segment.")
        else:
            split_df = make_treatment_holdout_split(pool, holdout_frac=float(hold_frac), seed=int(seed))
            counts = split_df["experiment_group"].value_counts().to_dict()
            st.write(f"Split ready: **{counts.get('treatment', 0):,} treatment** · **{counts.get('holdout', 0):,} holdout**")
            st.dataframe(split_df.head(20), use_container_width=True, hide_index=True)
            st.download_button(
                "Download target list CSV",
                data=split_df.to_csv(index=False).encode("utf-8"),
                file_name=f"smartcart_experiment_seed{int(seed)}.csv",
                mime="text/csv",
            )

    with tab_ana:
        st.caption("Upload a CSV with columns `experiment_group` (`treatment`/`holdout`) and `converted` (`0`/`1`). Processed in session only — never saved.")
        up = st.file_uploader("Upload experiment outcomes CSV", type=["csv"], key="exp_upload")
        if up is not None:
            try:
                out_df = pd.read_csv(up)
                stats_res = analyze_experiment_outcomes(out_df)
                a1, a2, a3 = st.columns(3)
                a1.metric("Treatment rate", f"{stats_res['rate_treatment']*100:.2f}%", f"n={stats_res['n_treatment']:,}")
                a2.metric("Holdout rate", f"{stats_res['rate_holdout']*100:.2f}%", f"n={stats_res['n_holdout']:,}")
                a3.metric(
                    "Observed lift",
                    f"{stats_res['lift_abs_pp']:+.2f} pp",
                    f"p = {stats_res['p_value']:.4f}",
                )
                st.caption(
                    f"95% CI: `[{stats_res['ci95_low_pp']:+.2f}, {stats_res['ci95_high_pp']:+.2f}]` percentage points · "
                    f"z = `{stats_res['z_stat']:.3f}` · "
                    + ("Statistically significant at alpha=0.05." if stats_res["significant_005"] else "Not statistically significant at alpha=0.05.")
                )
            except Exception as exc:
                st.error(f"Could not analyse uploaded file: {exc}")
        else:
            st.info("No outcome file uploaded yet. Export a target list in tab 2, attach outcomes (`converted` 0/1), and upload here.")

    render_footer()


if __name__ == "__main__":
    main()
