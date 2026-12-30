"""Data-driven persona builder matching segments to trait-based playbooks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_personas(
    df: pd.DataFrame,
    segments: np.ndarray,
    confidence: np.ndarray,
    seg_jaccard: dict[str, dict[str, float]],
    playbooks_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build honest, trait-based persona cards compared against overall averages.

    Never infers sensitive attributes. Names and playbooks derive strictly from
    measured income, spending, household size, deal/web behaviour, and stability.
    """
    work = df.copy()
    work["segment"] = segments
    work["confidence"] = confidence

    archetypes = playbooks_cfg.get("archetypes", {})
    avg_income = float(work["Income"].mean()) if "Income" in work.columns else 0.0
    avg_spend = float(work["total_spend"].mean()) if "total_spend" in work.columns else 0.0
    avg_kids = float(work["total_children"].mean()) if "total_children" in work.columns else 0.0
    avg_resp = float(work["Response"].mean()) if "Response" in work.columns else None
    avg_deals = float(work["NumDealsPurchases"].mean()) if "NumDealsPurchases" in work.columns else 0.0
    avg_web = float(work["NumWebVisitsMonth"].mean()) if "NumWebVisitsMonth" in work.columns else 0.0
    avg_purch = float(work["total_purchases"].mean()) if "total_purchases" in work.columns else 0.0

    used_keys: set[str] = set()
    personas: list[dict[str, Any]] = []
    seg_ids = sorted(int(c) for c in np.unique(segments) if c >= 0)

    for seg in seg_ids:
        sub = work[work["segment"] == seg]
        s_inc = float(sub["Income"].mean()) if "Income" in sub.columns else 0.0
        s_spd = float(sub["total_spend"].mean()) if "total_spend" in sub.columns else 0.0
        s_kid = float(sub["total_children"].mean()) if "total_children" in sub.columns else 0.0
        s_rec = float(sub["Recency"].mean()) if "Recency" in sub.columns else 0.0
        s_web = float(sub["NumWebVisitsMonth"].mean()) if "NumWebVisitsMonth" in sub.columns else 0.0
        s_deal = float(sub["NumDealsPurchases"].mean()) if "NumDealsPurchases" in sub.columns else 0.0
        s_pur = float(sub["total_purchases"].mean()) if "total_purchases" in sub.columns else 0.0
        s_resp = float(sub["Response"].mean()) if "Response" in sub.columns else None
        s_conf = float(sub["confidence"].mean())
        j_info = seg_jaccard.get(str(seg), {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0})

        # Select best matching playbook without guessing sensitive traits
        if s_inc >= avg_income * 1.12 and s_spd >= avg_spend * 1.3 and "affluent_omnispenders" not in used_keys:
            arch_key = "affluent_omnispenders"
        elif s_inc >= avg_income * 1.05 and s_spd <= avg_spend * 0.75 and "high_income_underengaged" not in used_keys:
            arch_key = "high_income_underengaged"
        elif s_spd <= avg_spend * 0.65 and (s_web >= avg_web or s_deal >= avg_deals * 0.95) and "value_browsers" not in used_keys:
            arch_key = "value_browsers"
        elif s_kid >= avg_kids * 1.1 and "family_steady" not in used_keys:
            arch_key = "family_steady"
        elif "established_midtier" not in used_keys:
            arch_key = "established_midtier"
        else:
            arch_key = next((k for k in archetypes if k not in used_keys), "established_midtier")
        used_keys.add(arch_key)

        pb = archetypes.get(arch_key, {})
        # Descriptive measured subtitle
        inc_tag = "High-income" if s_inc >= avg_income * 1.1 else ("Mid-income" if s_inc >= avg_income * 0.8 else "Budget-tier")
        spd_tag = "high-spend" if s_spd >= avg_spend * 1.25 else ("moderate-spend" if s_spd >= avg_spend * 0.65 else "low-spend")

        # Radar metrics normalised cleanly relative to overall average (1.0 = overall mean)
        radar = {
            "Income": round(s_inc / max(avg_income, 1.0), 2),
            "Spend": round(s_spd / max(avg_spend, 1.0), 2),
            "Purchases": round(s_pur / max(avg_purch, 1.0), 2),
            "Children": round(s_kid / max(avg_kids, 0.1), 2),
            "Web Visits": round(s_web / max(avg_web, 0.1), 2),
            "Deals": round(s_deal / max(avg_deals, 0.1), 2),
        }

        personas.append(
            {
                "segment_id": seg,
                "archetype_key": arch_key,
                "name": pb.get("title", f"Segment {seg}"),
                "trait_subtitle": f"{inc_tag}, {spd_tag}",
                "count": int(len(sub)),
                "share_pct": round(float(len(sub) / max(len(work), 1) * 100), 1),
                "mean_income": round(s_inc, 0),
                "mean_income_delta_pct": round((s_inc / max(avg_income, 1.0) - 1) * 100, 1),
                "mean_spend": round(s_spd, 0),
                "mean_spend_delta_pct": round((s_spd / max(avg_spend, 1.0) - 1) * 100, 1),
                "mean_children": round(s_kid, 2),
                "mean_recency": round(s_rec, 1),
                "mean_purchases": round(s_pur, 1),
                "mean_web_visits": round(s_web, 1),
                "response_rate_pct": round(s_resp * 100, 1) if s_resp is not None else None,
                "response_delta_pp": round((s_resp - avg_resp) * 100, 1)
                if (s_resp is not None and avg_resp is not None)
                else None,
                "avg_confidence": round(s_conf, 3),
                "jaccard_mean": j_info.get("mean", 0.0),
                "jaccard_ci_low": j_info.get("ci_low", 0.0),
                "jaccard_ci_high": j_info.get("ci_high", 0.0),
                "radar_vs_avg": radar,
                "summary": pb.get("summary", ""),
                "recommended_channel": pb.get("recommended_channel", ""),
                "primary_action": pb.get("primary_action", ""),
                "kpi_to_watch": pb.get("kpi_to_watch", ""),
                "avoid": pb.get("avoid", ""),
                "experiment_idea": pb.get("experiment_idea", ""),
                "overall_avg": {
                    "income": round(avg_income, 0),
                    "spend": round(avg_spend, 0),
                    "children": round(avg_kids, 2),
                    "response_rate_pct": round(avg_resp * 100, 1) if avg_resp is not None else None,
                },
            }
        )
    return personas
