"""Experiment Designer: power/sample size, deterministic split, and outcome analyser."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def calculate_sample_size(
    baseline_rate: float,
    mde_relative_pct: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, Any]:
    """Compute required sample size per arm for a two-sided two-proportion z-test."""
    p1 = float(baseline_rate)
    p2 = p1 * (1.0 + float(mde_relative_pct) / 100.0)
    if not (0.0 < p1 < 1.0):
        raise ValueError("baseline_rate must be between 0 and 1.")
    if not (0.0 < p2 < 1.0) or abs(p2 - p1) < 1e-6:
        raise ValueError("Effect size produces invalid or zero target rate.")

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    p_bar = 0.5 * (p1 + p2)
    num = (z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar)) + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))) ** 2
    n_per_arm = int(math.ceil(num / ((p2 - p1) ** 2)))
    return {
        "baseline_rate": round(p1, 4),
        "target_rate": round(p2, 4),
        "absolute_lift_pp": round((p2 - p1) * 100.0, 2),
        "mde_relative_pct": round(float(mde_relative_pct), 1),
        "alpha": alpha,
        "power": power,
        "n_per_arm": n_per_arm,
        "total_sample_needed": n_per_arm * 2,
    }


def make_treatment_holdout_split(
    df: pd.DataFrame,
    *,
    holdout_frac: float = 0.20,
    seed: int = 42,
    stratify_col: str | None = "segment",
) -> pd.DataFrame:
    """Create a reproducible stratified treatment/holdout assignment."""
    if not (0.05 <= holdout_frac <= 0.50):
        raise ValueError("holdout_frac must be between 0.05 and 0.50.")
    rng = np.random.default_rng(seed)
    out = df.copy()
    groups = np.full(len(out), "treatment", dtype=object)

    if stratify_col and stratify_col in out.columns:
        for _, idxs in out.groupby(stratify_col).groups.items():
            arr = np.asarray(list(idxs))
            rng.shuffle(arr)
            n_hold = max(int(round(len(arr) * holdout_frac)), 1) if len(arr) >= 2 else 0
            groups[out.index.get_indexer(arr[:n_hold])] = "holdout"
    else:
        perm = rng.permutation(len(out))
        n_hold = int(round(len(out) * holdout_frac))
        groups[perm[:n_hold]] = "holdout"

    out["experiment_group"] = groups
    out["split_seed"] = seed
    return out


def analyze_experiment_outcomes(
    df: pd.DataFrame,
    *,
    group_col: str = "experiment_group",
    outcome_col: str = "converted",
    treatment_label: str = "treatment",
    control_label: str = "holdout",
) -> dict[str, Any]:
    """Run two-proportion z-test with 95% confidence interval on experiment outcomes."""
    t_vals = pd.to_numeric(df.loc[df[group_col] == treatment_label, outcome_col], errors="coerce").dropna()
    c_vals = pd.to_numeric(df.loc[df[group_col] == control_label, outcome_col], errors="coerce").dropna()
    n_t, n_c = int(len(t_vals)), int(len(c_vals))
    if n_t == 0 or n_c == 0:
        raise ValueError("Both treatment and holdout groups must have at least 1 valid observation.")

    p_t = float(t_vals.mean())
    p_c = float(c_vals.mean())
    diff = p_t - p_c
    se_unpooled = math.sqrt(max(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c, 1e-12))
    ci_low, ci_high = diff - 1.96 * se_unpooled, diff + 1.96 * se_unpooled

    pooled = (float(t_vals.sum()) + float(c_vals.sum())) / (n_t + n_c)
    se_pooled = math.sqrt(max(pooled * (1 - pooled) * (1 / n_t + 1 / n_c), 1e-12))
    z_stat = diff / se_pooled
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

    return {
        "n_treatment": n_t,
        "n_holdout": n_c,
        "rate_treatment": round(p_t, 4),
        "rate_holdout": round(p_c, 4),
        "lift_abs_pp": round(diff * 100.0, 2),
        "lift_rel_pct": round((diff / p_c * 100.0), 1) if p_c > 0 else None,
        "ci95_low_pp": round(ci_low * 100.0, 2),
        "ci95_high_pp": round(ci_high * 100.0, 2),
        "z_stat": round(z_stat, 3),
        "p_value": round(p_val, 5),
        "significant_005": bool(p_val < 0.05),
    }
