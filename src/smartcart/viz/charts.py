"""Reusable Plotly chart builders styled consistently for Observatory Dark & Light themes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from smartcart.viz.theme import get_theme_tokens, segment_color, segment_shape


def _apply_layout(fig: go.Figure, tokens: dict[str, Any], title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        template=tokens["plotly_template"],
        title={"text": title, "font": {"size": 15, "color": tokens["text"]}} if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": tokens["text"], "family": "Inter, system-ui, sans-serif"},
        height=height,
        margin={"l": 40, "r": 24, "t": 46 if title else 20, "b": 40},
        legend={"bgcolor": "rgba(0,0,0,0)", "font": {"color": tokens["text"]}},
    )
    fig.update_xaxes(gridcolor=tokens["grid"], zerolinecolor=tokens["grid"])
    fig.update_yaxes(gridcolor=tokens["grid"], zerolinecolor=tokens["grid"])
    return fig


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha:.2f})"


def make_galaxy_plotly_3d(
    df: pd.DataFrame,
    pca_var: list[float],
    *,
    theme: str = "dark",
    segmented: bool = True,
    highlight_point: tuple[float, float, float] | None = None,
) -> go.Figure:
    """Plotly 3D fallback for the Customer Galaxy when WebGL/CDN Three.js is unavailable."""
    tokens = get_theme_tokens(theme)
    fig = go.Figure()
    if segmented:
        for seg in sorted(int(c) for c in df["segment"].unique()):
            sub = df[df["segment"] == seg]
            sizes = np.clip(np.sqrt(sub["total_spend"].clip(0)) * 0.25 + 4, 4, 15)
            base_hex = segment_color(seg, theme)
            colors_rgba = [
                _hex_to_rgba(base_hex, float(np.clip(c, 0.35, 1.0)))
                for c in sub["confidence"].to_numpy(dtype=float)
            ]
            fig.add_trace(
                go.Scatter3d(
                    x=sub["pca_x"],
                    y=sub["pca_y"],
                    z=sub["pca_z"],
                    mode="markers",
                    name=f"Segment {seg}",
                    marker={
                        "size": sizes,
                        "color": colors_rgba,
                        "symbol": segment_shape(seg) if segment_shape(seg) != "triangle-up" else "diamond",
                    },
                    text=[
                        f"ID {r.ID} | Seg {r.segment}<br>Spend: {r.total_spend:,.0f}<br>Income: {r.Income:,.0f}<br>Conf: {r.confidence:.2f}"
                        for r in sub.itertuples()
                    ],
                    hoverinfo="text",
                )
            )
    else:
        fig.add_trace(
            go.Scatter3d(
                x=df["pca_x"],
                y=df["pca_y"],
                z=df["pca_z"],
                mode="markers",
                name="All customers",
                marker={"size": 4.5, "color": tokens["muted"], "opacity": 0.65},
                hoverinfo="skip",
            )
        )

    if highlight_point is not None:
        fig.add_trace(
            go.Scatter3d(
                x=[highlight_point[0]],
                y=[highlight_point[1]],
                z=[highlight_point[2]],
                mode="markers+text",
                name="Your Customer",
                text=["★ You"],
                marker={"size": 12, "color": "#FFFFFF", "line": {"color": tokens["accent"], "width": 3}},
            )
        )

    v1, v2, v3 = [v * 100 for v in pca_var[:3]]
    fig.update_layout(
        template=tokens["plotly_template"],
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": tokens["text"]},
        height=500,
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        scene={
            "bgcolor": tokens["bg"],
            "xaxis_title": f"PC1 ({v1:.1f}% var)",
            "yaxis_title": f"PC2 ({v2:.1f}% var)",
            "zaxis_title": f"PC3 ({v3:.1f}% var)",
            "xaxis": {"gridcolor": tokens["grid"], "color": tokens["muted"]},
            "yaxis": {"gridcolor": tokens["grid"], "color": tokens["muted"]},
            "zaxis": {"gridcolor": tokens["grid"], "color": tokens["muted"]},
        },
        legend={"bgcolor": "rgba(0,0,0,0)"},
    )
    return fig


def make_persona_radar(radar_vs_avg: dict[str, float], seg_id: int, theme: str = "dark") -> go.Figure:
    """Radar chart comparing one segment against the overall average (1.0 dashed ring)."""
    tokens = get_theme_tokens(theme)
    cats = list(radar_vs_avg.keys())
    vals = list(radar_vs_avg.values())
    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=[1.0] * len(cats) + [1.0],
            theta=[*cats, cats[0]],
            name="Overall avg (1.0×)",
            line={"color": tokens["muted"], "dash": "dash", "width": 1.5},
            fill="none",
        )
    )
    col = segment_color(seg_id, theme)
    fig.add_trace(
        go.Scatterpolar(
            r=[*vals, vals[0]],
            theta=[*cats, cats[0]],
            name=f"Segment {seg_id}",
            line={"color": col, "width": 2.4},
            fill="toself",
            fillcolor=_hex_to_rgba(col, 0.32),
        )
    )
    max_r = max(2.0, max(vals) * 1.15)
    fig.update_layout(
        template=tokens["plotly_template"],
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": tokens["text"], "size": 11},
        polar={
            "bgcolor": "rgba(0,0,0,0)",
            "radialaxis": {"visible": True, "range": [0, max_r], "gridcolor": tokens["grid"]},
            "angularaxis": {"gridcolor": tokens["grid"]},
        },
        showlegend=True,
        legend={"orientation": "h", "y": -0.15},
        height=270,
        margin={"l": 30, "r": 30, "t": 18, "b": 34},
    )
    return fig


def make_coassignment_heatmap(matrix: list[list[float]], theme: str = "dark") -> go.Figure:
    """Bootstrap co-assignment confusion matrix heatmap."""
    tokens = get_theme_tokens(theme)
    arr = np.asarray(matrix, dtype=float)
    labels = [f"Seg {i}" for i in range(arr.shape[0])]
    fig = go.Figure(
        data=go.Heatmap(
            z=arr,
            x=labels,
            y=labels,
            colorscale=[[0, tokens["surface"]], [0.5, tokens["accent"]], [1, tokens["success"]]],
            zmin=0,
            zmax=1,
            text=np.round(arr, 2),
            texttemplate="%{text:.2f}",
        )
    )
    fig.update_xaxes(title="Bootstrap assigned segment")
    fig.update_yaxes(title="Reference segment", autorange="reversed")
    return _apply_layout(fig, tokens, "Bootstrap Co-Assignment Matrix", height=340)


def make_arena_sankey(df: pd.DataFrame, algo_left: str, algo_right: str, theme: str = "dark") -> go.Figure:
    """Sankey flow diagram showing how customers move between two clustering algorithms."""
    tokens = get_theme_tokens(theme)
    col_l = f"algo_{algo_left}"
    col_r = f"algo_{algo_right}"
    left_ids = sorted(int(c) for c in df[col_l].unique())
    right_ids = sorted(int(c) for c in df[col_r].unique())
    labels = [f"{algo_left.title()} S{c}" for c in left_ids] + [f"{algo_right.title()} S{c}" for c in right_ids]
    node_colors = [segment_color(c, theme) for c in left_ids] + [segment_color(c, theme) for c in right_ids]

    sources, targets, values = [], [], []
    ct = pd.crosstab(df[col_l], df[col_r])
    for i, lc in enumerate(left_ids):
        for j, rc in enumerate(right_ids):
            val = int(ct.loc[lc, rc]) if (lc in ct.index and rc in ct.columns) else 0
            if val > 0:
                sources.append(i)
                targets.append(len(left_ids) + j)
                values.append(val)

    fig = go.Figure(
        go.Sankey(
            node={"label": labels, "color": node_colors, "pad": 14, "thickness": 18},
            link={"source": sources, "target": targets, "value": values},
        )
    )
    return _apply_layout(fig, tokens, f"Customer Flow: {algo_left.title()} → {algo_right.title()}", height=360)


def make_profit_curve_chart(curve: list[dict[str, float]], budget_contacts: int, theme: str = "dark") -> go.Figure:
    """Compare cumulative model-targeted profit vs random targeting across contact counts."""
    tokens = get_theme_tokens(theme)
    x = [c["contacts"] for c in curve]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=[c["model_profit"] for c in curve],
            mode="lines",
            name="Model targeting",
            line={"color": tokens["accent"], "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=[c["random_profit"] for c in curve],
            mode="lines",
            name="Random targeting",
            line={"color": tokens["muted"], "dash": "dash", "width": 2},
        )
    )
    fig.add_hline(y=0, line_color=tokens["danger"], line_dash="dot", annotation_text="Break-even ($0)")
    fig.add_vline(x=budget_contacts, line_color=tokens["warning"], line_dash="dash", annotation_text="Budget cap")
    fig.update_xaxes(title="Customers contacted")
    fig.update_yaxes(title="Cumulative profit (assumed units)")
    return _apply_layout(fig, tokens, "Cumulative Profit Curve (Held-Out Assumptions)", height=360)


def make_drift_radar_chart(feature_rows: list[dict[str, Any]], theme: str = "dark") -> go.Figure:
    """Horizontal PSI bar chart with clear 0.10 / 0.25 alert thresholds."""
    tokens = get_theme_tokens(theme)
    feats = [r["feature"] for r in feature_rows[:12]][::-1]
    psis = [r["psi"] for r in feature_rows[:12]][::-1]
    colors = [
        tokens["danger"] if v >= 0.25 else (tokens["warning"] if v >= 0.10 else tokens["success"])
        for v in psis
    ]
    fig = go.Figure(go.Bar(x=psis, y=feats, orientation="h", marker_color=colors))
    fig.add_vline(x=0.10, line_dash="dash", line_color=tokens["warning"], annotation_text="Watch (0.10)")
    fig.add_vline(x=0.25, line_dash="dash", line_color=tokens["danger"], annotation_text="Major (0.25)")
    fig.update_xaxes(title="Population Stability Index (PSI)")
    return _apply_layout(fig, tokens, "Feature Drift (PSI vs Training Reference)", height=380)


def make_shap_drivers_chart(drivers: list[dict[str, Any]], theme: str = "dark") -> go.Figure:
    """Horizontal diverging bar chart for single-customer SHAP surrogate contributions."""
    tokens = get_theme_tokens(theme)
    ordered = list(reversed(drivers))
    labels = [f"{d['feature']} ({d['value']})" for d in ordered]
    vals = [d["shap_impact"] for d in ordered]
    colors = [tokens["success"] if v >= 0 else tokens["danger"] for v in vals]
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color=colors))
    fig.add_vline(x=0, line_color=tokens["muted"])
    fig.update_xaxes(title="SHAP contribution (surrogate model probability)")
    return _apply_layout(fig, tokens, "Top Model Drivers for This Customer", height=290)
