"""Page 8: Campaign War Room — Targeting ROI simulator, Beta Monte Carlo & calibration."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from app_ui.state import (
    get_theme_mode,
    load_metrics,
    load_response_holdout,
    render_footer,
    render_page_header,
)

from smartcart.business.campaign import simulate_campaign
from smartcart.viz.charts import make_profit_curve_chart
from smartcart.viz.theme import get_theme_tokens, segment_marker_char


def main() -> None:
    theme = get_theme_mode()
    tokens = get_theme_tokens(theme)
    metrics = load_metrics()
    holdout = load_response_holdout()
    rm = metrics.get("response_model")

    render_page_header(
        "WHAT SHOULD WE DO, COST & RETURN?",
        "Campaign War Room",
        "Stress-test targeting strategies on held-out data with editable cost/revenue assumptions and Beta-posterior Monte Carlo profit ranges.",
        """
        Every comparison runs strictly on the **held-out test split** that the response model never saw during training.
        - **All financial inputs are editable assumptions** (NOT verified company unit economics).
        - Profit uncertainty uses **Beta(1 + wins, 1 + losses)** Monte Carlo sampling so wide intervals remind you when sample sizes are small.
        - **Important:** Historical campaign response correlation is **not** causal incremental lift. Always run a holdout experiment before scaling.
        """,
    )

    if holdout is None or rm is None:
        st.warning("This dataset does not include a `Response` column, so the Campaign War Room is hidden.")
        render_footer()
        return

    st.info(
        "**Assumption Notice:** Budget, contact cost, and revenue per response below are editable **assumptions**. "
        "The dataset only contains constant placeholders (`Z_CostContact=3`, `Z_Revenue=11`)."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        budget = st.number_input("Campaign budget (assumption)", min_value=50.0, max_value=50000.0, value=600.0, step=50.0)
    with c2:
        cost = st.number_input("Cost per contact (assumption)", min_value=0.5, max_value=100.0, value=3.0, step=0.5)
    with c3:
        revenue = st.number_input("Revenue per response (assumption)", min_value=1.0, max_value=500.0, value=11.0, step=1.0)
    with c4:
        segs = sorted(int(s) for s in holdout["segment"].unique())
        target_segs = st.multiselect(
            "Segment-targeting pool",
            options=segs,
            default=[segs[0]],
            format_func=lambda s: f"{segment_marker_char(s)} Seg {s}",
        )

    sim = simulate_campaign(
        holdout,
        budget=float(budget),
        contact_cost=float(cost),
        revenue_per_response=float(revenue),
        target_segments=target_segs,
        n_sim=1000,
        seed=42,
    )

    st.caption(
        f"Budget reaches up to **{sim['max_contacts']:,}** of **{sim['holdout_n']:,}** held-out customers. "
        f"Break-even response rate: **{sim['break_even_response_rate']*100:.1f}%** "
        f"(holdout average: **{rm['base_response_rate_holdout']*100:.1f}%**)."
    )

    cols = st.columns(3)
    for ui_col, strat in zip(cols, sim["strategies"], strict=True):
        with ui_col:
            border = tokens["accent"] if strat["strategy"] == "Model" else tokens["border"]
            st.markdown(
                f"""
                <div class="obs-card" style="border-top:3px solid {border};">
                    <div class="obs-kicker">{strat['strategy'].upper()} TARGETING</div>
                    <div class="obs-kpi-value">{strat['expected_profit']:+,.0f}</div>
                    <div class="obs-muted" style="font-size:0.8rem;">
                        90% range: {strat['profit_p05']:+,.0f} to {strat['profit_p95']:+,.0f}<br/>
                        Contacts: {strat['contacts']:,} · Wins: {strat['responses']} ({strat['response_rate']*100:.1f}%)<br/>
                        ROI: {strat['roi_pct']:+.1f}% · P(profit &gt; 0): {strat['prob_profitable']*100:.0f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.plotly_chart(
        make_profit_curve_chart(sim["profit_curve"], sim["max_contacts"], theme=theme),
        use_container_width=True,
    )

    # Monte Carlo distribution histogram
    mc_fig = go.Figure()
    for i, strat in enumerate(sim["strategies"]):
        mc_fig.add_trace(
            go.Histogram(
                x=strat["profit_samples"],
                name=strat["strategy"],
                opacity=0.55,
                nbinsx=24,
                marker_color=[tokens["muted"], tokens["warning"], tokens["accent"]][i],
            )
        )
    mc_fig.add_vline(x=0, line_dash="dot", line_color=tokens["danger"])
    mc_fig.update_layout(
        barmode="overlay",
        template=tokens["plotly_template"],
        title="Monte Carlo Profit Uncertainty (Beta Posterior, 1,000 draws)",
        xaxis_title="Simulated profit (assumed units)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=310,
    )
    st.plotly_chart(mc_fig, use_container_width=True)

    st.divider()
    st.subheader("Response Model Evaluation & Leakage Audit")
    st.dataframe(pd.DataFrame(rm["metrics_table"]), use_container_width=True, hide_index=True)

    g1, g2 = st.columns(2)
    with g1:
        gain_fig = go.Figure()
        gm = rm["cumulative_gain_model"]
        gs = rm["cumulative_gain_segment"]
        gain_fig.add_trace(go.Scatter(x=[0, *[p["decile_pct"] for p in gm]], y=[0, *[p["cum_gain"] for p in gm]], name=rm["best_model_name"], line={"color": tokens["accent"], "width": 3}))
        gain_fig.add_trace(go.Scatter(x=[0, *[p["decile_pct"] for p in gs]], y=[0, *[p["cum_gain"] for p in gs]], name="Segment baseline", line={"color": tokens["warning"], "width": 2}))
        gain_fig.add_trace(go.Scatter(x=[0, 100], y=[0, 1], name="Random", line={"color": tokens["muted"], "dash": "dash"}))
        gain_fig.update_layout(
            template=tokens["plotly_template"],
            title="Cumulative Gain Curve (Held-Out)",
            xaxis_title="% of customers contacted",
            yaxis_title="% of responders captured",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
        )
        st.plotly_chart(gain_fig, use_container_width=True)
    with g2:
        cal = rm["calibration"]
        cal_fig = go.Figure()
        cal_fig.add_trace(go.Scatter(x=cal["mean_pred"], y=cal["frac_pos"], mode="lines+markers", name="Model", line={"color": tokens["accent"], "width": 2.5}))
        cal_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line={"color": tokens["muted"], "dash": "dash"}))
        cal_fig.update_layout(
            template=tokens["plotly_template"],
            title="Calibration Curve (Held-Out)",
            xaxis_title="Predicted probability",
            yaxis_title="Observed response rate",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
        )
        st.plotly_chart(cal_fig, use_container_width=True)

    st.caption(rm["leakage_audit"]["note"])
    render_footer()


if __name__ == "__main__":
    main()
