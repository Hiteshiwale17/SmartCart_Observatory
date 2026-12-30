"""Deterministic data cleaning with full row-level accounting and v1 fixes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class CleaningReport(BaseModel):
    """Structured audit report produced by `clean_raw_data`."""

    raw_rows: int
    cleaned_rows: int
    dropped_rows: int
    reference_date: str
    reference_year: int
    duplicates_with_id: int
    duplicates_excl_id: int
    dropped_duplicates_excl_id: int
    dropped_bad_birth_year: int
    dropped_extreme_income: int
    dropped_negative_income: int
    dropped_invalid_date: int
    missing_income_before_impute: int
    constant_columns_dropped: list[str] = Field(default_factory=list)
    education_mapping_applied: dict[str, int] = Field(default_factory=dict)
    marital_mapping_applied: dict[str, int] = Field(default_factory=dict)
    rare_marital_grouped: list[str] = Field(default_factory=list)
    skewness_raw: dict[str, float] = Field(default_factory=dict)
    skewness_log1p: dict[str, float] = Field(default_factory=dict)
    optional_columns: dict[str, Any] = Field(default_factory=dict)
    v1_comparison_age_note: str = ""


def _standardise_categories(
    series: pd.Series,
    mapping: dict[str, str],
    min_count: int,
    fallback: str,
) -> tuple[pd.Series, dict[str, int], list[str]]:
    """Map known rare/odd labels and fold any remaining labels below `min_count`."""
    cleaned = series.fillna("Unknown").astype(str).str.strip()
    mapped = cleaned.map(lambda v: mapping.get(v, v))
    counts = mapped.value_counts()
    rare = sorted(counts[counts < min_count].index.tolist())
    if rare:
        mapped = mapped.where(~mapped.isin(rare), fallback)
    return mapped, {str(k): int(v) for k, v in mapped.value_counts().items()}, rare


def clean_raw_data(
    raw_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    is_training: bool = True,
    reference_date_override: str | None = None,
    drop_duplicates: bool | None = None,
    filter_outliers: bool | None = None,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean raw customer dataset according to `config/features.yaml`.

    During training (`is_training=True`), outliers and exact non-ID duplicates are
    filtered **before** any imputer or scaler is fit. Every dropped row is counted.
    During scoring (`is_training=False`), we preserve rows so new customers and
    uploaded batches get predictions (while still standardising dates and categories).
    """
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    raw_rows = int(len(df))

    data_cfg = config["data"]
    outlier_cfg = data_cfg["outlier_rules"]
    cols_cfg = config["columns"]
    id_col = cols_cfg.get("id", "ID")
    date_col = cols_cfg.get("date", "Dt_Customer")

    # 1. Duplicate checks (with and without ID)
    duplicates_with_id = int(df.duplicated().sum())
    non_id_cols = [c for c in df.columns if c != id_col]
    duplicates_excl_id = int(df.duplicated(subset=non_id_cols).sum()) if non_id_cols else 0

    # 2. Constant columns dropped
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    if is_training and constant_cols:
        df = df.drop(columns=constant_cols)

    # 3. Date parsing (verified day-first on Kaggle CSV)
    dayfirst = bool(data_cfg.get("dayfirst_dates", True))
    dropped_invalid_date = 0
    if date_col in df.columns:
        parsed_dt = pd.to_datetime(df[date_col], dayfirst=dayfirst, errors="coerce")
        if parsed_dt.isna().mean() > 0.25 and dayfirst:
            # Fallback check for ISO/month-first uploads
            alt_dt = pd.to_datetime(df[date_col], dayfirst=False, errors="coerce")
            if alt_dt.isna().sum() < parsed_dt.isna().sum():
                parsed_dt = alt_dt
        df["_dt_parsed"] = parsed_dt
        if reference_date_override:
            ref_dt = pd.Timestamp(reference_date_override)
        elif parsed_dt.notna().any():
            ref_dt = parsed_dt.max()
        else:
            ref_dt = pd.Timestamp("2014-06-29")
    else:
        ref_dt = pd.Timestamp(reference_date_override or "2014-06-29")
        df["_dt_parsed"] = ref_dt

    # 4. Drop duplicates excluding ID (only during training unless overridden)
    do_drop_dups = (
        bool(outlier_cfg.get("drop_duplicates_excl_id", True))
        if drop_duplicates is None
        else drop_duplicates
    )
    dropped_duplicates_excl_id = 0
    if is_training and do_drop_dups and non_id_cols:
        present_non_id = [c for c in non_id_cols if c in df.columns]
        before = len(df)
        df = df.drop_duplicates(subset=present_non_id, keep="first")
        dropped_duplicates_excl_id = int(before - len(df))

    # 5. Outlier removal counted with explicit reasons (fit imputers/scalers AFTER this)
    do_filter = is_training if filter_outliers is None else filter_outliers
    dropped_bad_birth_year = 0
    dropped_extreme_income = 0
    dropped_negative_income = 0

    if "Income" in df.columns:
        df["Income"] = pd.to_numeric(df["Income"], errors="coerce")
    missing_income_before_impute = int(df["Income"].isna().sum()) if "Income" in df.columns else 0

    if do_filter:
        if "Year_Birth" in df.columns:
            min_yr = int(outlier_cfg.get("min_birth_year", 1920))
            yr_num = pd.to_numeric(df["Year_Birth"], errors="coerce")
            mask_bad_yr = yr_num.notna() & (yr_num < min_yr)
            dropped_bad_birth_year = int(mask_bad_yr.sum())
            df = df.loc[~mask_bad_yr]
        if "Income" in df.columns:
            max_inc = float(outlier_cfg.get("max_income", 200000.0))
            min_inc = float(outlier_cfg.get("min_income", 0.0))
            mask_high_inc = df["Income"].notna() & (df["Income"] > max_inc)
            dropped_extreme_income = int(mask_high_inc.sum())
            df = df.loc[~mask_high_inc]
            mask_neg_inc = df["Income"].notna() & (df["Income"] < min_inc)
            dropped_negative_income = int(mask_neg_inc.sum())
            df = df.loc[~mask_neg_inc]
        if date_col in df.columns:
            mask_bad_dt = df["_dt_parsed"].isna()
            dropped_invalid_date = int(mask_bad_dt.sum())
            df = df.loc[~mask_bad_dt]

    # 6. Standardise rare/odd categorical labels using explicit config mapping
    edu_counts: dict[str, int] = {}
    if "Education" in df.columns:
        df["Education"], edu_counts, _ = _standardise_categories(
            df["Education"],
            mapping=data_cfg.get("education_mapping", {}),
            min_count=int(data_cfg.get("rare_category_min_count", 10)),
            fallback="Other",
        )

    marital_counts: dict[str, int] = {}
    rare_marital: list[str] = []
    if "Marital_Status" in df.columns:
        df["Marital_Status"], marital_counts, rare_marital = _standardise_categories(
            df["Marital_Status"],
            mapping=data_cfg.get("marital_mapping", {}),
            min_count=int(data_cfg.get("rare_category_min_count", 10)),
            fallback=str(data_cfg.get("rare_marital_fallback", "Other")),
        )

    # 7. Store reference-date fields cleanly (fixed Age bug: ref_year - Year_Birth)
    df["_reference_date"] = ref_dt.strftime("%Y-%m-%d")
    df["_tenure_days"] = (ref_dt - df["_dt_parsed"]).dt.days.fillna(0).clip(lower=0).astype(float)
    df = df.drop(columns=["_dt_parsed"]).reset_index(drop=True)

    # 8. Measure skewness before/after log1p on monetary columns
    skew_raw: dict[str, float] = {}
    skew_log: dict[str, float] = {}
    for col in ["Income", *cols_cfg.get("spend_components", [])]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna().clip(lower=0)
            if len(vals) > 2:
                skew_raw[col] = round(float(vals.skew()), 3)
                skew_log[col] = round(float(np.log1p(vals).skew()), 3)

    # v1 age bug documentation
    v1_note = ""
    if "Year_Birth" in df.columns:
        v1_mean_age = float((2026 - pd.to_numeric(df["Year_Birth"], errors="coerce")).mean())
        v2_mean_age = float((ref_dt.year - pd.to_numeric(df["Year_Birth"], errors="coerce")).mean())
        v1_note = (
            f"Mean age shifted from {v1_mean_age:.1f} yrs (v1: 2026 - Year_Birth) "
            f"to {v2_mean_age:.1f} yrs (v2: {ref_dt.year} - Year_Birth)."
        )

    report = CleaningReport(
        raw_rows=raw_rows,
        cleaned_rows=int(len(df)),
        dropped_rows=int(raw_rows - len(df)),
        reference_date=ref_dt.strftime("%Y-%m-%d"),
        reference_year=int(ref_dt.year),
        duplicates_with_id=duplicates_with_id,
        duplicates_excl_id=duplicates_excl_id,
        dropped_duplicates_excl_id=dropped_duplicates_excl_id,
        dropped_bad_birth_year=dropped_bad_birth_year,
        dropped_extreme_income=dropped_extreme_income,
        dropped_negative_income=dropped_negative_income,
        dropped_invalid_date=dropped_invalid_date,
        missing_income_before_impute=missing_income_before_impute,
        constant_columns_dropped=constant_cols,
        education_mapping_applied=edu_counts,
        marital_mapping_applied=marital_counts,
        rare_marital_grouped=rare_marital,
        skewness_raw=skew_raw,
        skewness_log1p=skew_log,
        v1_comparison_age_note=v1_note,
    )
    return df, report
