"""Drift Radar: Population Stability Index (PSI), segment-mix shift, and drift simulator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_psi(reference: np.ndarray, current: np.ndarray, *, n_bins: int = 10) -> float:
    """Compute Population Stability Index between reference and incoming arrays.

    Rule of thumb:
    - < 0.10: Stable
    - 0.10 - 0.25: Moderate shift (watch)
    - >= 0.25: Major drift (retrain / investigate)
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 2 or len(cur) < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    eps = 1e-4
    ref_pct = np.clip(ref_counts / max(len(ref), 1), eps, None)
    cur_pct = np.clip(cur_counts / max(len(cur), 1), eps, None)
    ref_pct = ref_pct / ref_pct.sum()
    cur_pct = cur_pct / cur_pct.sum()
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_status(psi_value: float) -> str:
    """Translate PSI score into plain-English alert level."""
    if psi_value >= 0.25:
        return "major_drift"
    if psi_value >= 0.10:
        return "moderate_shift"
    return "stable"


def evaluate_batch_drift(
    ref_df: pd.DataFrame,
    new_df: pd.DataFrame,
    features: list[str],
    *,
    ref_segments: np.ndarray | None = None,
    new_segments: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare a new batch against training reference data via PSI & segment mix shift."""
    feature_rows: list[dict[str, Any]] = []
    for feat in features:
        if feat not in ref_df.columns or feat not in new_df.columns:
            continue
        psi = compute_psi(
            pd.to_numeric(ref_df[feat], errors="coerce").to_numpy(),
            pd.to_numeric(new_df[feat], errors="coerce").to_numpy(),
        )
        feature_rows.append(
            {
                "feature": feat,
                "psi": round(psi, 4),
                "status": psi_status(psi),
                "ref_mean": round(float(pd.to_numeric(ref_df[feat], errors="coerce").mean()), 2),
                "new_mean": round(float(pd.to_numeric(new_df[feat], errors="coerce").mean()), 2),
            }
        )
    feature_rows.sort(key=lambda r: r["psi"], reverse=True)
    max_psi = max((r["psi"] for r in feature_rows), default=0.0)
    mean_psi = float(np.mean([r["psi"] for r in feature_rows])) if feature_rows else 0.0

    mix_shift: list[dict[str, Any]] = []
    if ref_segments is not None and new_segments is not None:
        all_segs = sorted(int(c) for c in np.unique(np.concatenate([ref_segments, new_segments])) if c >= 0)
        for seg in all_segs:
            ref_pct = float(np.mean(ref_segments == seg) * 100.0)
            new_pct = float(np.mean(new_segments == seg) * 100.0)
            mix_shift.append(
                {
                    "segment": seg,
                    "ref_pct": round(ref_pct, 1),
                    "new_pct": round(new_pct, 1),
                    "shift_pp": round(new_pct - ref_pct, 1),
                }
            )

    return {
        "overall_status": psi_status(max_psi),
        "max_psi": round(max_psi, 4),
        "mean_psi": round(mean_psi, 4),
        "n_major": sum(1 for r in feature_rows if r["status"] == "major_drift"),
        "n_moderate": sum(1 for r in feature_rows if r["status"] == "moderate_shift"),
        "features": feature_rows,
        "segment_mix": mix_shift,
    }


def simulate_drifted_batch(
    ref_df: pd.DataFrame,
    *,
    income_shift_pct: float = 0.0,
    spend_shift_pct: float = 0.0,
    recency_shift_days: float = 0.0,
    sample_frac: float = 0.5,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a clearly labelled SIMULATED drifted batch for Drift Radar demos."""
    rng = np.random.default_rng(seed)
    n = max(int(round(len(ref_df) * sample_frac)), 20)
    idx = rng.choice(len(ref_df), size=min(n, len(ref_df)), replace=False)
    sim = ref_df.iloc[idx].copy().reset_index(drop=True)

    if "Income" in sim.columns and income_shift_pct != 0.0:
        sim["Income"] = (pd.to_numeric(sim["Income"], errors="coerce") * (1.0 + income_shift_pct / 100.0)).clip(0)
    for col in ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds", "total_spend"]:
        if col in sim.columns and spend_shift_pct != 0.0:
            sim[col] = (pd.to_numeric(sim[col], errors="coerce") * (1.0 + spend_shift_pct / 100.0)).clip(0)
    if "Recency" in sim.columns and recency_shift_days != 0.0:
        sim["Recency"] = (pd.to_numeric(sim["Recency"], errors="coerce") + recency_shift_days).clip(0, 100)
    return sim
