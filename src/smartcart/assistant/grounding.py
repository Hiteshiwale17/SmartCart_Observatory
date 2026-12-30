"""Numeric grounding validator ensuring every number in an answer matches computed stats."""

from __future__ import annotations

import re
from typing import Any


def build_grounded_answer(
    query_label: str,
    stats: dict[str, Any],
    *,
    filter_numbers: list[float] | None = None,
) -> tuple[str, list[float]]:
    """Generate a concise plain-English answer strictly from computed pandas stats."""
    n_m = int(stats["n_matched"])
    n_t = int(stats["n_total"])
    pct = float(stats["share_pct"])
    base_allowed = [float(x) for x in (filter_numbers or [])]
    if n_m == 0:
        return (
            f"Found 0 customers out of {n_t:,} (0.0%) matching: {query_label}. "
            "Try loosening one threshold.",
            [*base_allowed, 0.0, float(n_t), 0.0],
        )

    parts = [f"Found {n_m:,} of {n_t:,} customers ({pct:.1f}%) matching: {query_label}."]
    allowed: list[float] = [*base_allowed, float(n_m), float(n_t), pct]
    if "mean_income" in stats:
        val = float(stats["mean_income"])
        parts.append(f"Average income is {val:,.0f}.")
        allowed.append(val)
    if "mean_spend" in stats:
        val = float(stats["mean_spend"])
        parts.append(f"Average total spend is {val:,.0f}.")
        allowed.append(val)
    if "mean_confidence" in stats:
        val = float(stats["mean_confidence"])
        parts.append(f"Average segment confidence is {val:.3f}.")
        allowed.append(val)
    if "response_rate_pct" in stats:
        val = float(stats["response_rate_pct"])
        parts.append(f"Historical response rate is {val:.1f}% (association, not causation).")
        allowed.append(val)
    return " ".join(parts), allowed


def verify_numeric_grounding(answer_text: str, allowed_numbers: list[float], *, tol: float = 0.05) -> bool:
    """Verify every standalone number in `answer_text` matches an allowed computed value."""
    # Ignore ordinal tags like "75th" / "25th" used to describe quantile labels
    scrubbed = re.sub(r"\b\d+(?:st|nd|rd|th)\b", "", answer_text)
    tokens = re.findall(r"(?<![A-Za-z0-9_])(\d[\d,]*(?:\.\d+)?)", scrubbed)
    for tok in tokens:
        num = float(tok.replace(",", ""))
        if not any(abs(num - a) <= max(tol, tol * abs(a)) for a in allowed_numbers):
            return False
    return True
