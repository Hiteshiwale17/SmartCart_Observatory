"""Deterministic geometric constellation SVG avatars for Persona Cards."""

from __future__ import annotations

import math


def make_constellation_avatar_svg(
    segment_id: int,
    color: str,
    *,
    bg: str = "#0B1124",
    size: int = 84,
) -> str:
    """Generate a unique abstract constellation SVG emblem for each segment.

    Deliberately abstract (stars + orbital rings) — never implies demographics or gender.
    """
    cx = cy = size / 2.0
    n_stars = 4 + (int(segment_id) % 4)
    radius_outer = size * 0.36
    radius_inner = size * 0.19
    pts: list[tuple[float, float]] = []
    for i in range(n_stars):
        angle = (2.0 * math.pi * i / n_stars) - math.pi / 2.0 + segment_id * 0.35
        r = radius_outer if i % 2 == 0 else radius_inner
        pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))

    edges = "".join(
        f'<line x1="{pts[i][0]:.1f}" y1="{pts[i][1]:.1f}" '
        f'x2="{pts[(i + 1) % n_stars][0]:.1f}" y2="{pts[(i + 1) % n_stars][1]:.1f}" '
        f'stroke="{color}" stroke-opacity="0.55" stroke-width="1.5"/>'
        for i in range(n_stars)
    )
    spokes = "".join(
        f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{px:.1f}" y2="{py:.1f}" '
        f'stroke="{color}" stroke-opacity="0.22" stroke-width="1"/>'
        for px, py in pts
    )
    nodes = "".join(
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{3.6 if i % 2 == 0 else 2.5}" fill="{color}"/>'
        for i, (px, py) in enumerate(pts)
    )
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Segment {segment_id} constellation">'
        f'<rect width="{size}" height="{size}" rx="18" fill="{bg}" stroke="{color}" stroke-opacity="0.35"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{size * 0.40:.1f}" fill="none" stroke="{color}" stroke-opacity="0.16" stroke-dasharray="3 4"/>'
        f'{spokes}{edges}{nodes}'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{color}" fill-opacity="0.9"/>'
        f"</svg>"
    )
