"""Customer DNA: unique radial glyph SVG drawn from normalised customer feature values."""

from __future__ import annotations

import math


def make_customer_dna_svg(
    norm_values: dict[str, float],
    color: str,
    *,
    bg: str = "#0B1124",
    text_color: str = "#8E9AC0",
    size: int = 240,
    title: str = "",
) -> str:
    """Render a radial star-glyph encoding 0..1 normalised feature values."""
    items = list(norm_values.items())
    n = max(len(items), 1)
    cx = cy = size / 2.0
    max_r = size * 0.34
    base_r = size * 0.08

    rings = "".join(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{max_r * frac:.1f}" '
        f'fill="none" stroke="{text_color}" stroke-opacity="0.18" stroke-dasharray="2 3"/>'
        for frac in (0.33, 0.66, 1.0)
    )

    poly_pts: list[str] = []
    rays: list[str] = []
    labels: list[str] = []
    dots: list[str] = []
    for i, (name, raw_v) in enumerate(items):
        v = max(0.05, min(float(raw_v), 1.0))
        angle = (2.0 * math.pi * i / n) - math.pi / 2.0
        r = base_r + (max_r - base_r) * v
        px = cx + r * math.cos(angle)
        py = cy + r * math.sin(angle)
        lx = cx + (max_r + 18) * math.cos(angle)
        ly = cy + (max_r + 18) * math.sin(angle)
        poly_pts.append(f"{px:.1f},{py:.1f}")
        rays.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" '
            f'x2="{cx + max_r * math.cos(angle):.1f}" y2="{cy + max_r * math.sin(angle):.1f}" '
            f'stroke="{text_color}" stroke-opacity="0.22" stroke-width="1"/>'
        )
        dots.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="{color}"/>')
        short = name[:10]
        labels.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" fill="{text_color}" font-size="9" '
            f'font-family="system-ui, sans-serif" text-anchor="middle" dominant-baseline="middle">{short}</text>'
        )

    title_el = (
        f'<text x="{cx:.1f}" y="16" fill="{color}" font-size="11" font-weight="600" '
        f'font-family="system-ui, sans-serif" text-anchor="middle">{title}</text>'
        if title
        else ""
    )
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Customer DNA glyph">'
        f'<rect width="{size}" height="{size}" rx="14" fill="{bg}" stroke="{color}" stroke-opacity="0.25"/>'
        f"{title_el}{rings}{''.join(rays)}"
        f'<polygon points="{" ".join(poly_pts)}" fill="{color}" fill-opacity="0.24" stroke="{color}" stroke-width="2"/>'
        f"{''.join(dots)}{''.join(labels)}"
        f"</svg>"
    )
