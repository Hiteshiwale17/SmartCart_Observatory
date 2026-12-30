"""UI-side shared state, artifact caching, theme CSS, and helper widgets."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from smartcart.config import ARTIFACTS_DIR, load_features_config, load_playbooks_config
from smartcart.viz.theme import get_theme_tokens


@st.cache_data(show_spinner=False)
def load_metrics() -> dict[str, Any]:
    """Load precomputed `artifacts/metrics.json`."""
    path = ARTIFACTS_DIR / "metrics.json"
    if not path.exists():
        raise FileNotFoundError("artifacts/metrics.json not found. Run `python scripts/train.py` first.")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def load_cleaning_report() -> dict[str, Any]:
    """Load `artifacts/cleaning_report.json`."""
    path = ARTIFACTS_DIR / "cleaning_report.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def load_manifest() -> dict[str, Any]:
    """Load `artifacts/manifest.json`."""
    path = ARTIFACTS_DIR / "manifest.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def load_scored_customers() -> pd.DataFrame:
    """Load pre-scored customer dataset."""
    path = ARTIFACTS_DIR / "customers_scored.csv"
    if not path.exists():
        raise FileNotFoundError("artifacts/customers_scored.csv not found. Run `python scripts/train.py`.")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_response_holdout() -> pd.DataFrame | None:
    """Load held-out response predictions if Response column existed during training."""
    path = ARTIFACTS_DIR / "response_holdout.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Load `X_cluster.npy` and `X_2d.npy` arrays."""
    return np.load(ARTIFACTS_DIR / "X_cluster.npy"), np.load(ARTIFACTS_DIR / "X_2d.npy")


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> dict[str, Any]:
    """Load saved preprocessing pipeline, model, centroids, surrogate, and ranges."""
    path = ARTIFACTS_DIR / "model_bundle.joblib"
    if not path.exists():
        raise FileNotFoundError("artifacts/model_bundle.joblib not found. Run `python scripts/train.py`.")
    return joblib.load(path)


@st.cache_resource(show_spinner=False)
def load_whatif_pca_projector() -> dict[str, Any]:
    """Fit and cache a 3D PCA projector once for instant What-If star placement."""
    from sklearn.decomposition import PCA

    bundle = load_model_bundle()
    df = load_scored_customers()
    raw_cols = bundle["numeric_cols"] + bundle["categorical_cols"]
    X_ref = bundle["preprocessor"].transform(df[raw_cols])
    pca_3 = PCA(n_components=3, random_state=42).fit(X_ref)
    ref_3d = pca_3.transform(X_ref)
    return {
        "pca": pca_3,
        "ref_3d": ref_3d,
        "var_ratio": [float(v) for v in pca_3.explained_variance_ratio_],
        "raw_cols": raw_cols,
    }


@st.cache_data(show_spinner=False)
def load_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load features and playbooks YAML configs."""
    return load_features_config(), load_playbooks_config()


def get_theme_mode() -> str:
    """Return active UI theme mode (`dark` default or `light`)."""
    return str(st.session_state.get("theme_mode", "dark"))


def get_reduce_motion() -> bool:
    """Return whether user requested reduced motion."""
    return bool(st.session_state.get("reduce_motion", False))


def inject_observatory_css(mode: str = "dark", reduce_motion: bool = False) -> None:
    """Inject Observatory typography, surface styling, tabular nums, and flip-card CSS."""
    t = get_theme_tokens(mode)
    motion_css = (
        "*, *::before, *::after { animation-duration: 0.001ms !important; transition-duration: 0.001ms !important; }"
        if reduce_motion
        else ""
    )
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

        :root {{
            --obs-bg: {t['bg']};
            --obs-surface: {t['surface']};
            --obs-surface-alt: {t['surface_alt']};
            --obs-border: {t['border']};
            --obs-text: {t['text']};
            --obs-muted: {t['muted']};
            --obs-accent: {t['accent']};
        }}

        .stApp {{
            background-color: {t['bg']};
            color: {t['text']};
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
        }}
        .block-container {{
            padding-top: 4.15rem !important;
            padding-bottom: 1.75rem !important;
            max-width: 1400px;
        }}
        header[data-testid="stHeader"] {{
            background: {t['bg']}ee !important;
            backdrop-filter: blur(8px);
        }}
        .obs-card h1 a, .obs-card h2 a, .obs-card h3 a, .obs-card [data-testid="stHeaderActionElements"] {{
            display: none !important;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {t['surface']};
            border-right: 1px solid {t['border']};
        }}
        h1, h2, h3, .obs-display {{
            font-family: 'Space Grotesk', system-ui, sans-serif !important;
            color: {t['text']} !important;
            letter-spacing: -0.02em;
        }}
        p, li, label, .stMarkdown {{
            color: {t['text']};
        }}
        .obs-muted {{
            color: {t['muted']};
            font-size: 0.88rem;
        }}
        .obs-hero {{
            padding: 1.1rem 1.35rem;
            border-radius: 16px;
            background: linear-gradient(135deg, {t['surface']} 0%, {t['surface_alt']} 100%);
            border: 1px solid {t['border']};
            margin-bottom: 1rem;
        }}
        .obs-kicker {{
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: {t['accent']};
            margin-bottom: 0.25rem;
        }}
        .obs-metric-strip {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 0.75rem;
            margin: 0.75rem 0 1rem 0;
        }}
        .obs-kpi {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 0.85rem 1rem;
            font-variant-numeric: tabular-nums;
        }}
        .obs-kpi-label {{
            color: {t['muted']};
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }}
        .obs-kpi-value {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.32rem;
            font-weight: 700;
            color: {t['text']};
            margin-top: 0.2rem;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }}
        .obs-topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.75rem;
            padding: 0.55rem 0 0.85rem 0;
            margin: 0 0 0.85rem 0;
            border-bottom: 1px solid {t['border']};
            position: relative;
            z-index: 1;
        }}
        .obs-brand {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }}
        .obs-brand-mark {{
            width: 38px;
            height: 38px;
            flex-shrink: 0;
            border-radius: 10px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, {t['accent']}33, {t['surface_alt']});
            border: 1px solid {t['accent']}66;
            color: {t['accent']};
            font-size: 1.15rem;
            font-weight: 700;
            line-height: 1;
        }}
        .obs-brand-title {{
            font-family: 'Space Grotesk', system-ui, sans-serif;
            font-size: 1.3rem;
            font-weight: 700;
            color: {t['text']};
            line-height: 1.28;
            letter-spacing: -0.02em;
            margin: 0;
            padding: 0;
        }}
        .obs-brand-sub {{
            font-size: 0.78rem;
            color: {t['muted']};
            line-height: 1.3;
            margin-top: 2px;
        }}
        .obs-brand-tags {{
            display: flex;
            gap: 0.4rem;
            flex-wrap: wrap;
        }}
        .obs-kpi-sub {{
            color: {t['muted']};
            font-size: 0.76rem;
            margin-top: 0.15rem;
        }}
        .obs-badge {{
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            border: 1px solid {t['border']};
            background: {t['surface_alt']};
            color: {t['text']};
            margin-right: 0.35rem;
        }}
        .obs-explainer {{
            background: {t['surface']};
            border-left: 3px solid {t['accent']};
            border-radius: 8px;
            padding: 0.65rem 0.9rem;
            color: {t['muted']};
            font-size: 0.86rem;
            margin: 0.4rem 0 1rem 0;
        }}
        .obs-card {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 14px;
            padding: 1rem 1.15rem;
            height: 100%;
            transition: transform 180ms ease, border-color 180ms ease;
        }}
        .obs-card:hover {{
            border-color: {t['accent']}88;
            transform: translateY(-2px);
        }}
        .obs-footer {{
            margin-top: 2.2rem;
            padding-top: 0.9rem;
            border-top: 1px solid {t['border']};
            color: {t['muted']};
            font-size: 0.78rem;
        }}
        [data-testid="stMetricValue"] {{
            font-variant-numeric: tabular-nums;
        }}
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > input,
        div[data-testid="stTextInput"] input {{
            color: {t['text']} !important;
            -webkit-text-fill-color: {t['text']} !important;
            caret-color: {t['accent']} !important;
            background-color: {t['surface']} !important;
        }}
        div[data-baseweb="input"] {{
            border-color: {t['border']} !important;
            background-color: {t['surface']} !important;
        }}
        div[data-testid="stTextInput"] input::placeholder {{
            color: {t['muted']} !important;
            -webkit-text-fill-color: {t['muted']} !important;
        }}
        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{ animation-duration: 0.001ms !important; transition-duration: 0.001ms !important; }}
        }}
        {motion_css}
        @media (max-width: 640px) {{
            .obs-metric-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
            .obs-kpi-value {{ font-size: 1.2rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_top_brand_header(mode: str = "dark") -> None:
    """Render persistent top project title bar across every page."""
    t = get_theme_tokens(mode)
    st.markdown(
        f"""
        <div class="obs-topbar">
            <div class="obs-brand">
                <span class="obs-brand-mark">✦</span>
                <div>
                    <div class="obs-brand-title">SmartCart Observatory</div>
                    <div class="obs-brand-sub">Retail / Omnichannel Customer Intelligence &amp; Trust Lab</div>
                </div>
            </div>
            <div class="obs-brand-tags">
                <span class="obs-badge" style="border-color:{t['accent']}55; color:{t['accent']};">Historical Snapshot 2012–2014</span>
                <span class="obs-badge">No API Key Needed</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(kicker: str, title: str, subtitle: str, explainer: str) -> None:
    """Render consistent Observatory hero header and plain-English explainer."""
    st.markdown(
        f"""
        <div class="obs-hero">
            <div class="obs-kicker">{kicker}</div>
            <h1 style="margin:0; font-size:1.75rem;">{title}</h1>
            <div class="obs-muted" style="margin-top:0.25rem;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("What am I looking at?", expanded=False):
        st.markdown(explainer)


def render_footer() -> None:
    """Render honest attribution & data-framing footer on every page."""
    st.markdown(
        """
        <div class="obs-footer">
            <strong>SmartCart Observatory</strong> — Historical snapshot (2012–2014) of retail / omnichannel customer data.
            Not live data. Explanations describe model boundaries, not causation. Campaign numbers are editable assumptions.
            Dataset credit: <a href="https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis" target="_blank">
            Kaggle Customer Personality Analysis</a> by Akash Patel (CC0 Public Domain).
        </div>
        """,
        unsafe_allow_html=True,
    )


def score_single_customer(raw_input: dict[str, Any], bundle: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """Score a single new customer using the exact saved preprocessing Pipeline."""
    from smartcart.data.cleaning import clean_raw_data
    from smartcart.features.engineering import build_features
    from smartcart.features.pipeline import check_out_of_range
    from smartcart.models.clustering import predict_with_centroids

    df_in = pd.DataFrame([raw_input])
    clean_df, _ = clean_raw_data(df_in, cfg, is_training=False, filter_outliers=False)
    feat_df, _ = build_features(clean_df, cfg, **bundle["thresholds"])
    cols = bundle["numeric_cols"] + bundle["categorical_cols"]
    X_new = bundle["preprocessor"].transform(feat_df[cols])
    X_space = bundle["space_pca"].transform(X_new) if bundle.get("space_pca") is not None else X_new

    pred, second, margin = predict_with_centroids(
        X_space, bundle["centroids"], bundle["cluster_ids"]
    )
    warnings = check_out_of_range(feat_df.iloc[0].to_dict(), bundle["training_ranges"])
    return {
        "segment": int(pred[0]),
        "second_segment": int(second[0]),
        "confidence_margin": round(float(margin[0]), 3),
        "features": feat_df.iloc[0].to_dict(),
        "X_space": X_space,
        "warnings": warnings,
    }
