"""Boardroom PDF Report generator using pure-Python fpdf2."""

from __future__ import annotations

from typing import Any

from fpdf import FPDF


def _safe_ascii(text: object) -> str:
    """Ensure Helvetica built-in PDF font handles unicode punctuation safely."""
    s = str(text)
    replacements = {
        "—": "-",
        "–": "-",
        "×": "x",
        "→": "->",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "•": "-",
        "≥": ">=",
        "≤": "<=",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", "replace").decode("latin-1")


def build_boardroom_pdf(metrics: dict[str, Any], cleaning_report: dict[str, Any]) -> bytes:
    """Build an executive PDF summarising segments, trust scores, actions, and limitations."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    # Header banner
    pdf.set_fill_color(7, 11, 22)
    pdf.rect(0, 0, 210, 34, style="F")
    pdf.set_text_color(110, 231, 249)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(14, 9)
    pdf.cell(0, 8, _safe_ascii("SmartCart Observatory - Boardroom Report"))
    pdf.set_text_color(233, 237, 251)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_xy(14, 19)
    ds = metrics["dataset"]
    pdf.cell(
        0,
        6,
        _safe_ascii(
            f"Source: {ds['file_name']} ({ds['cleaned_rows']} cleaned / {ds['raw_rows']} raw rows) | "
            f"Ref date: {ds['reference_date']} | {ds['domain_label']}"
        ),
    )

    pdf.set_text_color(15, 23, 42)
    pdf.set_y(40)

    # Executive Metrics
    sel = metrics["selected_model"]
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, _safe_ascii("1. Selected Segmentation Model & Trust"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    summary_lines = [
        f"Chosen model: {sel['algorithm']} with k = {sel['k']} ({sel['scaling_mode']} scaling, {sel['space']} space).",
        f"Silhouette: {sel['silhouette']} | Davies-Bouldin: {sel['davies_bouldin']} | Calinski-Harabasz: {sel['calinski_harabasz']}.",
        f"Bootstrap stability ARI: {sel['bootstrap_ari_mean']} (95% CI: {sel['bootstrap_ari_ci_low']} to {sel['bootstrap_ari_ci_high']}, {sel['bootstrap_runs']} runs).",
        f"Fence-sitters (confidence < {sel['fence_sitter_threshold']}): {sel['fence_sitter_count']} customers ({sel['fence_sitter_pct']}%).",
        f"Null test beats shuffled data: {metrics['null_test']['beats_null']} (real {metrics['null_test']['real_silhouette']} vs null {metrics['null_test']['null_silhouette_mean']}, p = {metrics['null_test']['p_value']}).",
        f"Surrogate decision tree test fidelity: {metrics['surrogate']['fidelity_test']:.1%} (explains model boundaries, not causation).",
    ]
    for line in summary_lines:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 6, _safe_ascii(f"- {line}"), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(3)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, _safe_ascii("2. Customer Segments & Suggested Actions"), new_x="LMARGIN", new_y="NEXT")
    for p in metrics["personas"]:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(
            0,
            6,
            _safe_ascii(
                f"Segment {p['segment_id']}: {p['name']} ({p['count']} customers, {p['share_pct']}%)"
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 9.5)
        pdf.multi_cell(
            0,
            5,
            _safe_ascii(
                f"Mean income: {p['mean_income']:,.0f} | Mean spend: {p['mean_spend']:,.0f} | "
                f"Response rate: {p['response_rate_pct']}% | Jaccard stability: {p['jaccard_mean']:.2f}\n"
                f"Channel: {p['recommended_channel']} | Action: {p['primary_action']}\n"
                f"Experiment idea: {p['experiment_idea']}"
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(2)

    # Response Model summary
    rm = metrics.get("response_model")
    if rm:
        pdf.ln(2)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, _safe_ascii("3. Campaign Response Model (Held-Out)"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9.5)
        for row in rm["metrics_table"]:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                0,
                5,
                _safe_ascii(
                    f"- {row['model']}: PR-AUC {row['pr_auc']}, ROC-AUC {row['roc_auc']}, "
                    f"Brier {row['brier']}, Top-20% lift {row['top_20pct_lift']}x"
                ),
                new_x="LMARGIN",
                new_y="NEXT",
            )

    pdf.ln(3)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, _safe_ascii("4. Data Quality, Cleaning & Limitations"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(
        0,
        5,
        _safe_ascii(
            f"- Dropped {cleaning_report.get('dropped_rows', 0)} rows before fitting scalers/imputers: "
            f"{cleaning_report.get('dropped_duplicates_excl_id', 0)} non-ID duplicates, "
            f"{cleaning_report.get('dropped_bad_birth_year', 0)} birth year < 1920, "
            f"{cleaning_report.get('dropped_extreme_income', 0)} extreme income.\n"
            "- Historical snapshot only (2012-2014). Not live customer data.\n"
            "- Clustering and SHAP explanations describe the model's rules, not causal drivers.\n"
            "- Campaign revenue/cost figures in the simulator are editable assumptions, not verified business impact.\n"
            "- Credit: Kaggle 'Customer Personality Analysis' by Akash Patel (CC0 Public Domain)."
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    return bytes(pdf.output())
