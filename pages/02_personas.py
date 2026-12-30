"""Page 2: Persona Cards — Trait-based constellation cards with flip view & playbooks."""

from __future__ import annotations

import streamlit as st
from app_ui.state import get_theme_mode, load_metrics, render_footer, render_page_header

from smartcart.viz.charts import make_persona_radar
from smartcart.viz.svg_avatar import make_constellation_avatar_svg
from smartcart.viz.theme import get_theme_tokens, segment_color, segment_marker_char


def main() -> None:
    theme = get_theme_mode()
    tokens = get_theme_tokens(theme)
    metrics = load_metrics()
    personas = metrics["personas"]

    render_page_header(
        "WHO ARE OUR CUSTOMERS?",
        "Persona Cards",
        "Flip each constellation card to switch between measured statistics vs. overall averages and suggested action playbooks.",
        """
        Every persona is built purely from **measured customer traits** (spending, income, purchases, children, web visits, deals) —
        never inferred sensitive attributes. Avatars are abstract constellation glyphs representing each segment.
        - **Jaccard stability** (0 to 1) tells you how reliably the same segment re-appears across bootstrap resamples.
        - **Action playbooks** come from `config/playbooks.yaml` and are **hypotheses to A/B test**, not guaranteed ROI.
        """,
    )

    cols = st.columns(min(len(personas), 3))
    for i, p in enumerate(personas):
        seg_id = int(p["segment_id"])
        color = segment_color(seg_id, theme)
        avatar_svg = make_constellation_avatar_svg(seg_id, color, bg=tokens["bg"], size=74)
        with cols[i % len(cols)]:
            st.markdown(
                f"""
                <div class="obs-card" style="border-top: 3px solid {color}; margin-bottom:0.5rem;">
                    <div style="display:flex; gap:0.85rem; align-items:center;">
                        <div>{avatar_svg}</div>
                        <div>
                            <div class="obs-kicker" style="color:{color};">{segment_marker_char(seg_id)} SEGMENT {seg_id} · {p['share_pct']:.1f}%</div>
                            <h3 style="margin:0.05rem 0; font-size:1.18rem;">{p['name']}</h3>
                            <div class="obs-muted" style="font-size:0.8rem;">{p['trait_subtitle']} · <span style="white-space:nowrap;">n = {p['count']:,}</span></div>
                        </div>
                    </div>
                    <div style="margin-top:0.65rem;">
                        <span class="obs-badge">Avg conf: {p['avg_confidence']:.2f}</span>
                        <span class="obs-badge">Jaccard: {p['jaccard_mean']:.2f} ({p['jaccard_ci_low']:.2f}–{p['jaccard_ci_high']:.2f})</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            flipped = st.toggle(
                "Flip to action playbook",
                value=False,
                key=f"persona_flip_{seg_id}",
            )
            if not flipped:
                st.plotly_chart(
                    make_persona_radar(p["radar_vs_avg"], seg_id, theme=theme),
                    use_container_width=True,
                    key=f"persona_radar_{seg_id}",
                )
                r1, r2 = st.columns(2)
                r1.metric("Avg Income", f"{p['mean_income']:,.0f}", f"{p['mean_income_delta_pct']:+.1f}% vs avg")
                r2.metric("Avg Spend", f"{p['mean_spend']:,.0f}", f"{p['mean_spend_delta_pct']:+.1f}% vs avg")
                r3, r4 = st.columns(2)
                r3.metric("Purchases", f"{p['mean_purchases']:.1f}", f"{p['mean_children']:.2f} avg kids")
                if p["response_rate_pct"] is not None:
                    r4.metric("Hist. Response", f"{p['response_rate_pct']:.1f}%", f"{p['response_delta_pp']:+.1f} pp vs avg")
            else:
                st.markdown(
                    f"""
                    <div class="obs-card" style="background:{tokens['surface_alt']};">
                        <div class="obs-kicker" style="color:{color};">PLAYBOOK (TESTABLE HYPOTHESIS)</div>
                        <p style="font-size:0.86rem; margin-top:0.3rem;"><strong>Summary:</strong> {p['summary']}</p>
                        <p style="font-size:0.86rem;"><strong>Recommended channel:</strong> {p['recommended_channel']}</p>
                        <p style="font-size:0.86rem;"><strong>Suggested action:</strong> {p['primary_action']}</p>
                        <p style="font-size:0.86rem;"><strong>KPI to watch:</strong> {p['kpi_to_watch']}</p>
                        <p style="font-size:0.86rem;"><strong>Avoid:</strong> {p['avoid']}</p>
                        <p style="font-size:0.86rem;"><strong>Experiment idea:</strong> {p['experiment_idea']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.divider()
    st.subheader("Surrogate Model Rules (Plain English)")
    st.caption(metrics["surrogate"]["disclaimer"] + f"  ·  Held-out fidelity: **{metrics['surrogate']['fidelity_test']:.1%}**")
    for seg, rules in metrics["surrogate"]["segment_rules"].items():
        with st.expander(f"Rules predicting Segment {seg}", expanded=False):
            for r in rules:
                st.code(r, language="text")

    render_footer()


if __name__ == "__main__":
    main()
