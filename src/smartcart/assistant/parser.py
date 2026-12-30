"""Strict Pydantic filter schema and rule-based NL parser (no code execution)."""

from __future__ import annotations

import re
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field

ALLOWED_FILTER_COLS = frozenset(
    {
        "segment",
        "Income",
        "total_spend",
        "age",
        "total_children",
        "Recency",
        "total_purchases",
        "NumWebVisitsMonth",
        "NumDealsPurchases",
        "NumWebPurchases",
        "NumCatalogPurchases",
        "NumStorePurchases",
        "confidence",
        "high_income_low_spend",
        "Response",
        "Education",
        "Marital_Status",
    }
)


class FilterCondition(BaseModel):
    """One validated pandas filter predicate."""

    column: str
    op: Literal["eq", "gt", "gte", "lt", "lte", "in"]
    value: float | int | str | list[float | int | str]

    def model_post_init(self, __context: Any) -> None:
        if self.column not in ALLOWED_FILTER_COLS:
            raise ValueError(f"Disallowed filter column: {self.column}")


class CustomerQuery(BaseModel):
    """Validated structured query executed safely via pandas."""

    raw_question: str
    conditions: list[FilterCondition] = Field(default_factory=list)
    fence_sitters_only: bool = False
    summary_label: str = "Matching customers"
    sort_by: str | None = None
    ascending: bool = False
    limit: int = 10


def parse_question_to_query(
    question: str,
    df: pd.DataFrame,
    *,
    fence_threshold: float = 0.70,
) -> CustomerQuery:
    """Parse plain-English questions into a validated `CustomerQuery` using rules only."""
    q = question.strip()
    ql = q.lower()
    conditions: list[FilterCondition] = []
    notes: list[str] = []

    # Segment filter (e.g., "segment 2", "seg 0", "cluster 1")
    seg_match = re.search(r"\b(?:segment|seg|cluster)\s*(\d+)\b", ql)
    if seg_match:
        seg_id = int(seg_match.group(1))
        conditions.append(FilterCondition(column="segment", op="eq", value=seg_id))
        notes.append(f"segment = {seg_id}")

    # Quantile thresholds from dataset
    inc_q75 = float(df["Income"].quantile(0.75)) if "Income" in df.columns else 65000.0
    inc_q25 = float(df["Income"].quantile(0.25)) if "Income" in df.columns else 35000.0
    spd_q75 = float(df["total_spend"].quantile(0.75)) if "total_spend" in df.columns else 900.0
    spd_q25 = float(df["total_spend"].quantile(0.25)) if "total_spend" in df.columns else 70.0

    # Numeric income comparisons (e.g., "income > 70000", "income above 60k")
    inc_num = re.search(r"income\s*(?:>|>=|above|over|more than)\s*(\d+(?:\.\d+)?)\s*(k)?", ql)
    inc_lt = re.search(r"income\s*(?:<|<=|below|under|less than)\s*(\d+(?:\.\d+)?)\s*(k)?", ql)
    if inc_num:
        val = float(inc_num.group(1)) * (1000.0 if inc_num.group(2) else 1.0)
        conditions.append(FilterCondition(column="Income", op="gte", value=round(val, 2)))
        notes.append(f"Income >= {val:,.0f}")
    elif inc_lt:
        val = float(inc_lt.group(1)) * (1000.0 if inc_lt.group(2) else 1.0)
        conditions.append(FilterCondition(column="Income", op="lte", value=round(val, 2)))
        notes.append(f"Income <= {val:,.0f}")
    elif "high income" in ql or "high-income" in ql or "rich" in ql or "affluent" in ql:
        conditions.append(FilterCondition(column="Income", op="gte", value=round(inc_q75, 2)))
        notes.append(f"high income (>= 75th pct: {inc_q75:,.0f})")
    elif "low income" in ql or "low-income" in ql or "budget" in ql:
        conditions.append(FilterCondition(column="Income", op="lte", value=round(inc_q25, 2)))
        notes.append(f"low income (<= 25th pct: {inc_q25:,.0f})")

    # Spending filters
    spd_gt = re.search(r"spend(?:ing)?\s*(?:>|>=|above|over|more than)\s*(\d+(?:\.\d+)?)", ql)
    spd_lt = re.search(r"spend(?:ing)?\s*(?:<|<=|below|under|less than)\s*(\d+(?:\.\d+)?)", ql)
    if spd_gt:
        val = float(spd_gt.group(1))
        conditions.append(FilterCondition(column="total_spend", op="gte", value=round(val, 2)))
        notes.append(f"total_spend >= {val:,.0f}")
    elif spd_lt:
        val = float(spd_lt.group(1))
        conditions.append(FilterCondition(column="total_spend", op="lte", value=round(val, 2)))
        notes.append(f"total_spend <= {val:,.0f}")
    elif "low spend" in ql or "low-spend" in ql or "under-spend" in ql or "underspend" in ql:
        conditions.append(FilterCondition(column="total_spend", op="lte", value=round(spd_q25, 2)))
        notes.append(f"low spend (<= 25th pct: {spd_q25:,.0f})")
    elif "high spend" in ql or "high-spend" in ql or "big spend" in ql or "top spend" in ql:
        conditions.append(FilterCondition(column="total_spend", op="gte", value=round(spd_q75, 2)))
        notes.append(f"high spend (>= 75th pct: {spd_q75:,.0f})")

    # Fence-sitters / low confidence
    fence_only = False
    if "fence" in ql or "uncertain" in ql or "low confidence" in ql or "low-confidence" in ql:
        fence_only = True
        conditions.append(FilterCondition(column="confidence", op="lt", value=fence_threshold))
        notes.append(f"confidence < {fence_threshold:.2f}")

    # Responders
    if "respond" in ql and "non" not in ql and "didn't" not in ql:
        if "Response" in df.columns:
            conditions.append(FilterCondition(column="Response", op="eq", value=1))
            notes.append("Response = 1")
    elif ("non-respond" in ql or "no response" in ql) and "Response" in df.columns:
        conditions.append(FilterCondition(column="Response", op="eq", value=0))
        notes.append("Response = 0")

    # Children
    if "no child" in ql or "childless" in ql or "without child" in ql or "no kids" in ql:
        conditions.append(FilterCondition(column="total_children", op="eq", value=0))
        notes.append("total_children = 0")
    elif "with child" in ql or "families" in ql or "family" in ql or "kids" in ql:
        conditions.append(FilterCondition(column="total_children", op="gte", value=1))
        notes.append("total_children >= 1")

    # Education / marital
    for edu in ["PhD", "Master", "Graduation", "Basic"]:
        if edu.lower() in ql:
            conditions.append(FilterCondition(column="Education", op="eq", value=edu))
            notes.append(f"Education = {edu}")
            break
    for ms in ["Partnered", "Single"]:
        if ms.lower() in ql:
            conditions.append(FilterCondition(column="Marital_Status", op="eq", value=ms))
            notes.append(f"Marital_Status = {ms}")
            break

    # Sort preference
    sort_by = "total_spend" if "spend" in ql else ("Income" if "income" in ql else "confidence")
    ascending = "lowest" in ql or "least" in ql or "fence" in ql

    return CustomerQuery(
        raw_question=q,
        conditions=conditions,
        fence_sitters_only=fence_only,
        summary_label=", ".join(notes) if notes else "All customers (no filter matched)",
        sort_by=sort_by if sort_by in df.columns else None,
        ascending=ascending,
    )


def execute_customer_query(df: pd.DataFrame, query: CustomerQuery) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply validated filter predicates with pure pandas and return summary statistics."""
    mask = pd.Series(True, index=df.index)
    for cond in query.conditions:
        if cond.column not in df.columns:
            continue
        col = df[cond.column]
        if cond.op == "eq":
            mask &= col == cond.value
        elif cond.op == "gt":
            mask &= pd.to_numeric(col, errors="coerce") > float(cond.value)  # type: ignore[arg-type]
        elif cond.op == "gte":
            mask &= pd.to_numeric(col, errors="coerce") >= float(cond.value)  # type: ignore[arg-type]
        elif cond.op == "lt":
            mask &= pd.to_numeric(col, errors="coerce") < float(cond.value)  # type: ignore[arg-type]
        elif cond.op == "lte":
            mask &= pd.to_numeric(col, errors="coerce") <= float(cond.value)  # type: ignore[arg-type]
        elif cond.op == "in" and isinstance(cond.value, list):
            mask &= col.isin(cond.value)

    matched = df.loc[mask].copy()
    if query.sort_by and query.sort_by in matched.columns:
        matched = matched.sort_values(query.sort_by, ascending=query.ascending)

    n_total = len(df)
    n_match = len(matched)
    stats: dict[str, Any] = {
        "n_matched": int(n_match),
        "n_total": int(n_total),
        "share_pct": round(float(n_match / max(n_total, 1) * 100.0), 1),
    }
    if n_match > 0:
        if "Income" in matched.columns:
            stats["mean_income"] = round(float(matched["Income"].mean()), 0)
        if "total_spend" in matched.columns:
            stats["mean_spend"] = round(float(matched["total_spend"].mean()), 0)
        if "confidence" in matched.columns:
            stats["mean_confidence"] = round(float(matched["confidence"].mean()), 3)
        if "Response" in matched.columns:
            stats["response_rate_pct"] = round(float(matched["Response"].mean() * 100.0), 1)
    return matched, stats
