"""Reproducible scikit-learn preprocessing Pipeline & out-of-range checks."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

ScalingMode = Literal["log1p_standard", "robust", "raw_standard"]


def _safe_log1p(x: np.ndarray) -> np.ndarray:
    """Clip negatives to 0 then apply log1p (module-level for pickle compatibility)."""
    return np.log1p(np.clip(x, a_min=0.0, a_max=None))


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    *,
    log1p_cols: list[str] | None = None,
    mode: ScalingMode = "log1p_standard",
) -> ColumnTransformer:
    """Construct a reproducible ColumnTransformer for clustering features.

    Supports three scaling strategies so M2 can empirically compare raw vs log1p vs robust.
    """
    log_set = set(log1p_cols or [])
    skewed_cols = [c for c in numeric_cols if c in log_set]
    plain_cols = [c for c in numeric_cols if c not in log_set]

    transformers: list[tuple[str, Any, list[str]]] = []

    if mode == "log1p_standard":
        if skewed_cols:
            skew_pipe = Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("log1p", FunctionTransformer(_safe_log1p, feature_names_out="one-to-one")),
                    ("scale", StandardScaler()),
                ]
            )
            transformers.append(("num_log", skew_pipe, skewed_cols))
        if plain_cols:
            plain_pipe = Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]
            )
            transformers.append(("num_plain", plain_pipe, plain_cols))
    elif mode == "robust":
        if numeric_cols:
            rob_pipe = Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", RobustScaler()),
                ]
            )
            transformers.append(("num_robust", rob_pipe, numeric_cols))
    elif mode == "raw_standard":
        if numeric_cols:
            raw_pipe = Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]
            )
            transformers.append(("num_raw", raw_pipe, numeric_cols))
    else:
        raise ValueError(f"Unknown scaling mode: {mode}")

    if categorical_cols:
        cat_pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def compute_training_ranges(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, dict[str, float]]:
    """Capture min/max/median/p05/p95 for numeric training features to flag out-of-range inputs."""
    ranges: dict[str, dict[str, float]] = {}
    for col in numeric_cols:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(vals) == 0:
            continue
        ranges[col] = {
            "min": float(vals.min()),
            "p05": float(vals.quantile(0.05)),
            "median": float(vals.median()),
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=0)),
            "p95": float(vals.quantile(0.95)),
            "max": float(vals.max()),
        }
    return ranges


def check_out_of_range(
    row: dict[str, Any] | pd.Series,
    ranges: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    """Return warnings for any numeric feature outside the training `[min, max]` range."""
    warnings: list[dict[str, Any]] = []
    for col, bounds in ranges.items():
        if col not in row:
            continue
        val = row[col]
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        fval = float(val)
        if fval < bounds["min"] or fval > bounds["max"]:
            warnings.append(
                {
                    "feature": col,
                    "value": round(fval, 3),
                    "train_min": round(bounds["min"], 3),
                    "train_max": round(bounds["max"], 3),
                }
            )
    return warnings
