"""Feature builder declared in `config/features.yaml` with zero-safe division."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

LEAKAGE_COLUMNS = frozenset(
    {
        "ID",
        "Dt_Customer",
        "Year_Birth",
        "AcceptedCmp1",
        "AcceptedCmp2",
        "AcceptedCmp3",
        "AcceptedCmp4",
        "AcceptedCmp5",
        "Response",
        "Complain",
        "Z_CostContact",
        "Z_Revenue",
        "_reference_date",
    }
)


def build_features(
    df: pd.DataFrame,
    config: dict[str, Any],
    *,
    income_q75: float | None = None,
    spend_q25: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Build engineered features safely without touching campaign/target columns.

    Returns the enriched dataframe (retaining profiling columns separately) and
    fitted thresholds (`income_q75`, `spend_q25`) so new customers use training quantiles.
    """
    out = df.copy()
    cols_cfg = config["columns"]
    spend_cols = [c for c in cols_cfg.get("spend_components", []) if c in out.columns]
    ref_year = 2014
    if "_reference_date" in out.columns and out["_reference_date"].notna().any():
        ref_year = int(str(out["_reference_date"].iloc[0])[:4])

    # Core demographic & household features
    if "Year_Birth" in out.columns:
        out["age"] = (ref_year - pd.to_numeric(out["Year_Birth"], errors="coerce")).clip(18, 100)
    if "Kidhome" in out.columns or "Teenhome" in out.columns:
        kids = pd.to_numeric(out.get("Kidhome", 0), errors="coerce").fillna(0)
        teens = pd.to_numeric(out.get("Teenhome", 0), errors="coerce").fillna(0)
        out["total_children"] = (kids + teens).astype(float)

    # Tenure
    if "_tenure_days" in out.columns:
        out["tenure_days"] = pd.to_numeric(out["_tenure_days"], errors="coerce").fillna(0).clip(0)
    else:
        out["tenure_days"] = 0.0

    # Monetary features
    if spend_cols:
        spend_numeric = out[spend_cols].apply(pd.to_numeric, errors="coerce").fillna(0).clip(0)
        out["total_spend"] = spend_numeric.sum(axis=1).astype(float)
    else:
        out["total_spend"] = 0.0

    # Safe spend-to-income ratio (zero income -> 0.0)
    income_num = pd.to_numeric(out.get("Income", np.nan), errors="coerce")
    safe_income = income_num.where(income_num > 0, np.nan)
    out["spend_to_income"] = (out["total_spend"] / safe_income).replace([np.inf, -np.inf], 0.0)
    out["spend_to_income"] = out["spend_to_income"].fillna(0.0).clip(0.0, 2.0)

    # Safe category shares (zero total spend -> 0.0)
    denom = out["total_spend"].replace(0, np.nan)
    if "MntWines" in out.columns:
        out["share_wines"] = (
            pd.to_numeric(out["MntWines"], errors="coerce").fillna(0) / denom
        ).fillna(0.0).clip(0, 1)
    if "MntMeatProducts" in out.columns:
        out["share_meat"] = (
            pd.to_numeric(out["MntMeatProducts"], errors="coerce").fillna(0) / denom
        ).fillna(0.0).clip(0, 1)
    if "MntGoldProds" in out.columns:
        out["share_gold"] = (
            pd.to_numeric(out["MntGoldProds"], errors="coerce").fillna(0) / denom
        ).fillna(0.0).clip(0, 1)
    fresh_parts = [c for c in ["MntFruits", "MntFishProducts", "MntSweetProducts"] if c in out.columns]
    if fresh_parts:
        fresh_sum = out[fresh_parts].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
        out["share_fresh"] = (fresh_sum / denom).fillna(0.0).clip(0, 1)

    # High-income / low-spend flag using training quantiles (fit once!)
    valid_inc = income_num.dropna()
    q75 = (
        float(income_q75)
        if income_q75 is not None
        else (float(valid_inc.quantile(0.75)) if len(valid_inc) > 0 else 65000.0)
    )
    q25 = (
        float(spend_q25)
        if spend_q25 is not None
        else (float(out["total_spend"].quantile(0.25)) if len(out) > 0 else 70.0)
    )
    out["high_income_low_spend"] = (
        (income_num.fillna(-1) >= q75) & (out["total_spend"] <= q25)
    ).astype(float)

    # Omnichannel purchase frequency (only if purchase count columns exist)
    channel_cols = [
        c for c in ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"] if c in out.columns
    ]
    if channel_cols:
        chan_num = out[channel_cols].apply(pd.to_numeric, errors="coerce").fillna(0).clip(0)
        out["total_purchases"] = chan_num.sum(axis=1).astype(float)
        if "NumWebPurchases" in out.columns:
            p_denom = out["total_purchases"].replace(0, np.nan)
            out["web_purchase_share"] = (
                pd.to_numeric(out["NumWebPurchases"], errors="coerce").fillna(0) / p_denom
            ).fillna(0.0).clip(0, 1)
        if "NumDealsPurchases" in out.columns:
            deals = pd.to_numeric(out["NumDealsPurchases"], errors="coerce").fillna(0).clip(0)
            all_p = (out["total_purchases"] + deals).replace(0, np.nan)
            out["deal_share"] = (deals / all_p).fillna(0.0).clip(0, 1)

    # Convenience profiling column (NOT for clustering!)
    cmp_cols = [c for c in cols_cfg.get("campaign_history_cols", []) if c in out.columns]
    if cmp_cols:
        out["total_past_campaigns"] = (
            out[cmp_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).astype(int)
        )

    thresholds = {"income_q75": round(q75, 2), "spend_q25": round(q25, 2)}
    return out, thresholds


def get_clustering_columns(
    df: pd.DataFrame,
    config: dict[str, Any],
    *,
    include_candidates: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return `(numeric_cols, categorical_cols)` strictly excluding forbidden/leakage columns."""
    excluded = set(config.get("excluded_from_clustering", [])) | LEAKAGE_COLUMNS
    excluded.add("total_past_campaigns")

    base_numeric = [
        "Income",
        "age",
        "total_children",
        "tenure_days",
        "Recency",
        "total_spend",
        "MntWines",
        "MntFruits",
        "MntMeatProducts",
        "MntFishProducts",
        "MntSweetProducts",
        "MntGoldProds",
        "total_purchases",
        "NumWebVisitsMonth",
    ]
    candidate_numeric = [
        "spend_to_income",
        "share_wines",
        "share_meat",
        "share_gold",
        "share_fresh",
        "high_income_low_spend",
        "web_purchase_share",
        "deal_share",
    ]
    selected_candidates = (
        candidate_numeric if include_candidates is None else list(include_candidates)
    )
    numeric_cols = [
        c
        for c in [*base_numeric, *selected_candidates]
        if c in df.columns and c not in excluded
    ]
    categorical_cols = [
        c for c in ["Education", "Marital_Status"] if c in df.columns and c not in excluded
    ]
    # Hard safety assertion against leakage
    for col in [*numeric_cols, *categorical_cols]:
        if col in LEAKAGE_COLUMNS or col.startswith("AcceptedCmp") or col == "Response":
            raise ValueError(f"Leakage guard triggered: forbidden column '{col}' in clustering!")
    return numeric_cols, categorical_cols
