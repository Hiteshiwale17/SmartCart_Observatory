"""Observatory dark/light theme tokens and segment color/shape encoders."""

from __future__ import annotations

from typing import Any

# Segment accents are chosen for high legibility on dark deep-space & clean light surfaces.
SEGMENT_COLORS_DARK = ["#6EE7F9", "#FBBF24", "#F472B6", "#A3E635", "#A78BFA", "#FB7185"]
SEGMENT_COLORS_LIGHT = ["#0284C7", "#D97706", "#DB2777", "#4D7C0F", "#7C3AED", "#E11D48"]
SEGMENT_SHAPES = ["circle", "diamond", "square", "triangle-up", "cross", "hexagon"]
SEGMENT_SHAPE_LABELS = ["●", "◆", "■", "▲", "+", "⬡"]


def get_theme_tokens(mode: str = "dark") -> dict[str, Any]:
    """Return palette & typography tokens for `dark` (default) or `light` Observatory themes."""
    if mode == "light":
        return {
            "mode": "light",
            "bg": "#F4F6FB",
            "surface": "#FFFFFF",
            "surface_alt": "#EAEFF8",
            "border": "#D2DAEB",
            "text": "#0F172A",
            "muted": "#475569",
            "accent": "#0284C7",
            "success": "#15803D",
            "warning": "#B45309",
            "danger": "#BE123C",
            "grid": "rgba(15, 23, 42, 0.08)",
            "segment_colors": SEGMENT_COLORS_LIGHT,
            "plotly_template": "plotly_white",
        }
    return {
        "mode": "dark",
        "bg": "#070B16",
        "surface": "#111831",
        "surface_alt": "#162040",
        "border": "#24325B",
        "text": "#E9EDFB",
        "muted": "#8E9AC0",
        "accent": "#6EE7F9",
        "success": "#A3E635",
        "warning": "#FBBF24",
        "danger": "#FB7185",
        "grid": "rgba(142, 154, 192, 0.14)",
        "segment_colors": SEGMENT_COLORS_DARK,
        "plotly_template": "plotly_dark",
    }


def segment_color(seg_id: int, mode: str = "dark") -> str:
    """Return consistent segment color for a given cluster ID."""
    palette = get_theme_tokens(mode)["segment_colors"]
    return palette[int(seg_id) % len(palette)]


def segment_shape(seg_id: int) -> str:
    """Return Plotly marker shape for accessibility (never colour-only)."""
    return SEGMENT_SHAPES[int(seg_id) % len(SEGMENT_SHAPES)]


def segment_marker_char(seg_id: int) -> str:
    """Return compact geometric glyph paired with segment ID."""
    return SEGMENT_SHAPE_LABELS[int(seg_id) % len(SEGMENT_SHAPE_LABELS)]
