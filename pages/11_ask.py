"""Page 11: Ask SmartCart — Validated NL filter parser (zero code execution, grounded stats)."""

from __future__ import annotations

import streamlit as st
from app_ui.state import load_metrics, load_scored_customers, render_footer, render_page_header

from smartcart.assistant.grounding import build_grounded_answer, verify_numeric_grounding
from smartcart.assistant.parser import execute_customer_query, parse_question_to_query

EXAMPLES = [
    ("High income, low spend", "high income but low spending"),
    ("Uncertain fence-sitters", "show uncertain fence-sitters"),
    ("PhD, Seg 1, no kids", "PhD customers in segment 1 with no kids"),
    ("High-spend family responders", "families with high spend who responded"),
    ("Income > 70k, spend < 300", "income > 70k spending < 300"),
]


def _set_example_query(text: str) -> None:
    """Update the single text_input state key before rerun renders."""
    st.session_state["ask_query_input"] = text


def main() -> None:
    df = load_scored_customers()
    metrics = load_metrics()
    fence_thr = float(metrics["selected_model"]["fence_sitter_threshold"])

    render_page_header(
        "QUESTION YOUR CUSTOMERS",
        "Ask SmartCart",
        "Ask plain-English questions — translated into a validated Pydantic filter object executed strictly with pandas. Works 100% locally with zero API keys.",
        """
        Safety & Honesty guarantees:
        - **Never executes generated code.** Questions map to a strict allow-listed `FilterCondition` schema.
        - **Numeric grounding check:** Every number in the generated answer is verified against the computed pandas result.
        - Works completely offline using a deterministic rule-based parser (no paid LLM key required).
        """,
    )

    # Initialise single source-of-truth session key once
    if "ask_query_input" not in st.session_state:
        st.session_state["ask_query_input"] = EXAMPLES[0][1]

    st.caption("Try an example question:")
    row1 = st.columns(3)
    for i in range(3):
        label, text = EXAMPLES[i]
        row1[i].button(
            label,
            key=f"ask_ex_{i}",
            use_container_width=True,
            on_click=_set_example_query,
            args=(text,),
        )
    row2 = st.columns([1, 1, 1])
    for i in range(3, 5):
        label, text = EXAMPLES[i]
        row2[i - 3].button(
            label,
            key=f"ask_ex_{i}",
            use_container_width=True,
            on_click=_set_example_query,
            args=(text,),
        )

    question = st.text_input(
        "Ask a question about your customers",
        placeholder="e.g., high income but low spending in segment 2",
        key="ask_query_input",
    )

    if not question.strip():
        st.info("Type a question above or click any example button to filter customers.")
        render_footer()
        return

    query = parse_question_to_query(question, df, fence_threshold=fence_thr)
    matched, stats = execute_customer_query(df, query)
    cond_nums = [float(c.value) for c in query.conditions if isinstance(c.value, (int, float))]
    answer, allowed = build_grounded_answer(query.summary_label, stats, filter_numbers=cond_nums)
    grounded = verify_numeric_grounding(answer, allowed)

    st.markdown(
        f"""
        <div class="obs-card" style="margin:0.75rem 0;">
            <div class="obs-kicker">{'NUMERIC GROUNDING VERIFIED' if grounded else 'GROUNDING CHECK FLAGGED'}</div>
            <p style="font-size:1.02rem; margin:0.35rem 0 0 0;">{answer}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Matched", f"{stats['n_matched']:,}", f"{stats['share_pct']:.1f}% of {stats['n_total']:,}")
    if stats["n_matched"] > 0:
        k2.metric("Avg Income", f"{stats.get('mean_income', 0):,.0f}")
        k3.metric("Avg Spend", f"{stats.get('mean_spend', 0):,.0f}")
        k4.metric("Avg Confidence", f"{stats.get('mean_confidence', 0):.3f}")

    with st.expander("View validated filter JSON (no code execution)", expanded=False):
        st.json(query.model_dump())

    if matched.empty:
        st.info("No matching customers found. Try loosening one filter phrase.")
    else:
        show_cols = [
            c
            for c in [
                "ID",
                "segment",
                "Income",
                "total_spend",
                "total_purchases",
                "total_children",
                "confidence",
                "Education",
                "Marital_Status",
                "Response",
            ]
            if c in matched.columns
        ]
        st.dataframe(matched[show_cols].head(50), use_container_width=True, hide_index=True)

    render_footer()


if __name__ == "__main__":
    main()
