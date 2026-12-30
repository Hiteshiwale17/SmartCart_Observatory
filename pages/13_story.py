"""Page 13: Story Mode — Guided 90-second recruiter walkthrough."""

from __future__ import annotations

import streamlit as st
from app_ui.state import load_metrics, render_footer, render_page_header

STEPS = [
    {
        "title": "1 / 4 · Customer Galaxy — Who are our customers?",
        "page": "pages/01_galaxy.py",
        "cta": "Open Customer Galaxy",
        "body": (
            "Start with the big picture: **{n:,} cleaned retail / omnichannel customers** projected onto 3D PCA axes. "
            "Instead of forcing k=4 like the old notebook, we swept K-Means, Agglomerative, GMM, and HDBSCAN (`k=2..10`). "
            "The winning model is **`{algo}` with k={k}** (`log1p_standard`, full scaled space), chosen for both separation "
            "(silhouette **{sil:.3f}**) and bootstrap stability (ARI **{ari:.3f}**)."
        ),
    },
    {
        "title": "2 / 4 · Trust Lab — How sure are we?",
        "page": "pages/05_trust_lab.py",
        "cta": "Open Trust Lab",
        "body": (
            "Anyone can make pretty cluster colours — even on random noise. The Trust Lab runs a **column-shuffled null test** "
            "(real silhouette **{sil:.3f}** vs null mean **{null_sil:.3f}**, beats null = **{beats}**), "
            "shows per-segment **Jaccard stability**, and lets you stress-test the model by injecting noise or dropping 20% of customers."
        ),
    },
    {
        "title": "3 / 4 · What-If Studio — Why is a customer in this segment?",
        "page": "pages/03_what_if.py",
        "cta": "Open What-If Studio",
        "body": (
            "Every new customer passes through the exact saved **scikit-learn Pipeline / ColumnTransformer**. "
            "A shallow decision-tree surrogate (**{fid:.1%} held-out fidelity**) explains the model's rules and per-customer SHAP drivers. "
            "The counterfactual finder adjusts *only* behavioural features — labelled clearly as model behaviour, not causal advice."
        ),
    },
    {
        "title": "4 / 4 · Campaign War Room — What should we do next?",
        "page": "pages/08_war_room.py",
        "cta": "Open Campaign War Room",
        "body": (
            "For marketing decisions, we trained a separate leak-audited campaign response model (**{resp_model}**). "
            "On held-out data it reaches **PR-AUC {pr_auc:.3f}** (vs segment baseline **{base_pr:.3f}**), "
            "**Brier {brier:.3f}**, and **{lift:.2f}× lift in the top 20%**. "
            "All budget/cost/revenue inputs are editable assumptions with Beta-posterior Monte Carlo profit ranges."
        ),
    },
]


def main() -> None:
    metrics = load_metrics()
    sel = metrics["selected_model"]
    rm = metrics.get("response_model") or {}
    rm_rows = {r["model"]: r for r in rm.get("metrics_table", [])}
    best_rm = rm_rows.get(rm.get("best_model_name", ""), {})
    base_rm = rm_rows.get("segment_average_baseline", {})

    render_page_header(
        "GUIDED 90-SECOND TOUR",
        "Story Mode",
        "A recruiter-friendly walkthrough linking all five core questions with live metrics straight from artifacts/metrics.json.",
        "Use **Back** and **Next** to step through the four key chapters of SmartCart Observatory, or jump straight into any interactive page.",
    )

    step_idx = int(st.session_state.get("story_step", 0))
    step_idx = max(0, min(step_idx, len(STEPS) - 1))
    st.progress((step_idx + 1) / len(STEPS))

    step = STEPS[step_idx]
    formatted_body = step["body"].format(
        n=metrics["dataset"]["cleaned_rows"],
        algo=sel["algorithm"].upper(),
        k=sel["k"],
        sil=sel["silhouette"],
        ari=sel["bootstrap_ari_mean"],
        null_sil=metrics["null_test"]["null_silhouette_mean"],
        beats=metrics["null_test"]["beats_null"],
        fid=metrics["surrogate"]["fidelity_test"],
        resp_model=rm.get("best_model_name", "N/A"),
        pr_auc=best_rm.get("pr_auc", 0.0),
        base_pr=base_rm.get("pr_auc", 0.0),
        brier=best_rm.get("brier", 0.0),
        lift=best_rm.get("top_20pct_lift", 0.0),
    )

    st.markdown(
        f"""
        <div class="obs-card" style="padding:1.5rem 1.7rem; margin:0.75rem 0;">
            <div class="obs-kicker">CHAPTER {step_idx + 1} OF {len(STEPS)}</div>
            <h2 style="margin:0.2rem 0 0.6rem 0;">{step['title']}</h2>
            <p style="font-size:1.02rem; line-height:1.65;">{formatted_body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav1, nav2, nav3 = st.columns([1, 1.4, 1])
    with nav1:
        if st.button("← Back", disabled=(step_idx == 0), use_container_width=True):
            st.session_state["story_step"] = step_idx - 1
            st.rerun()
    with nav2:
        st.page_link(step["page"], label=f"Jump to: {step['cta']}", use_container_width=True)
    with nav3:
        if st.button("Next →", type="primary", disabled=(step_idx == len(STEPS) - 1), use_container_width=True):
            st.session_state["story_step"] = step_idx + 1
            st.rerun()

    render_footer()


if __name__ == "__main__":
    main()
