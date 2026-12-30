"""Unit tests for theme tokens, SVG avatars, DNA glyphs, Plotly charts, and PDF export."""

from __future__ import annotations

import pandas as pd

from smartcart.viz.charts import (
    make_arena_sankey,
    make_coassignment_heatmap,
    make_drift_radar_chart,
    make_galaxy_plotly_3d,
    make_persona_radar,
    make_profit_curve_chart,
    make_shap_drivers_chart,
)
from smartcart.viz.dna_glyph import make_customer_dna_svg
from smartcart.viz.pdf_report import build_boardroom_pdf
from smartcart.viz.svg_avatar import make_constellation_avatar_svg
from smartcart.viz.theme import get_theme_tokens, segment_color, segment_marker_char, segment_shape


def test_theme_tokens_and_svg_generators():
    for mode in ("dark", "light"):
        t = get_theme_tokens(mode)
        assert t["mode"] == mode
        col = segment_color(0, mode)
        assert col.startswith("#")
    assert segment_shape(1) == "diamond"
    assert segment_marker_char(0) == "●"

    avatar = make_constellation_avatar_svg(0, "#6EE7F9")
    assert avatar.startswith("<svg") and avatar.endswith("</svg>")

    dna = make_customer_dna_svg({"Income": 0.7, "Spend": 0.4, "Recency": 0.9}, "#FBBF24", title="ID 42")
    assert "<polygon" in dna and "ID 42" in dna


def test_plotly_charts_render_traces():
    df = pd.DataFrame(
        {
            "ID": [1, 2, 3, 4],
            "segment": [0, 0, 1, 1],
            "total_spend": [100, 900, 300, 500],
            "Income": [30000, 80000, 45000, 55000],
            "confidence": [0.9, 0.7, 0.8, 0.5],
            "pca_x": [0.1, 1.2, -0.5, -0.8],
            "pca_y": [0.2, -0.4, 0.6, 0.1],
            "pca_z": [-0.1, 0.3, 0.2, -0.4],
            "algo_kmeans": [0, 0, 1, 1],
            "algo_gmm": [0, 1, 1, 1],
        }
    )
    f3d = make_galaxy_plotly_3d(df, [0.35, 0.15, 0.10], theme="dark", segmented=True, highlight_point=(0, 0, 0))
    assert len(f3d.data) == 3
    f3d_crowd = make_galaxy_plotly_3d(df, [0.35, 0.15, 0.10], theme="light", segmented=False)
    assert len(f3d_crowd.data) == 1

    rad = make_persona_radar({"Income": 1.2, "Spend": 0.8, "Deals": 1.0}, 0, theme="dark")
    assert len(rad.data) == 2

    hm = make_coassignment_heatmap([[0.9, 0.1], [0.2, 0.8]], theme="dark")
    assert len(hm.data) == 1

    sk = make_arena_sankey(df, "kmeans", "gmm", theme="light")
    assert len(sk.data) == 1

    pc = make_profit_curve_chart([{"contacts": 10, "model_profit": 50, "random_profit": -10}], 10)
    assert len(pc.data) == 2

    dr = make_drift_radar_chart([{"feature": "Income", "psi": 0.3}, {"feature": "Recency", "psi": 0.05}])
    assert len(dr.data) == 1

    sd = make_shap_drivers_chart([{"feature": "Income", "value": 70000, "shap_impact": 0.18}])
    assert len(sd.data) == 1


def test_pdf_report_bytes():
    metrics = {
        "dataset": {
            "file_name": "test.csv",
            "cleaned_rows": 100,
            "raw_rows": 110,
            "reference_date": "2014-06-29",
            "domain_label": "retail / omnichannel customer data",
        },
        "selected_model": {
            "algorithm": "kmeans",
            "k": 3,
            "scaling_mode": "log1p_standard",
            "space": "full_scaled",
            "silhouette": 0.25,
            "davies_bouldin": 1.4,
            "calinski_harabasz": 400.0,
            "bootstrap_ari_mean": 0.88,
            "bootstrap_ari_ci_low": 0.80,
            "bootstrap_ari_ci_high": 0.94,
            "bootstrap_runs": 20,
            "fence_sitter_threshold": 0.70,
            "fence_sitter_count": 10,
            "fence_sitter_pct": 10.0,
        },
        "null_test": {"beats_null": True, "real_silhouette": 0.25, "null_silhouette_mean": 0.10, "p_value": 0.09},
        "surrogate": {"fidelity_test": 0.89},
        "personas": [
            {
                "segment_id": 0,
                "name": "High-Spend Loyalists",
                "count": 35,
                "share_pct": 35.0,
                "mean_income": 75000,
                "mean_spend": 1300,
                "response_rate_pct": 25.0,
                "jaccard_mean": 0.89,
                "recommended_channel": "Catalog",
                "primary_action": "Early access bundles.",
                "experiment_idea": "Holdout test.",
            }
        ],
        "response_model": {
            "metrics_table": [
                {"model": "logistic_regression", "pr_auc": 0.65, "roc_auc": 0.90, "brier": 0.09, "top_20pct_lift": 3.5}
            ]
        },
    }
    pdf_bytes = build_boardroom_pdf(metrics, {"dropped_rows": 10, "dropped_duplicates_excl_id": 6, "dropped_bad_birth_year": 3, "dropped_extreme_income": 1})
    assert pdf_bytes[:4] == b"%PDF"
    assert len(pdf_bytes) > 1000
