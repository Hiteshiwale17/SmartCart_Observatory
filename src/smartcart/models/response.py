"""Supervised campaign response model with leakage audit, calibration, and lift."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _make_response_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def _bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn,
    *,
    n_boot: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(float(metric_fn(yt, y_prob[idx])))
    if not vals:
        return (0.0, 0.0)
    return (round(float(np.quantile(vals, 0.025)), 4), round(float(np.quantile(vals, 0.975)), 4))


def compute_cumulative_gain(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    """Compute decile cumulative gain and lift curve on held-out customers."""
    df = pd.DataFrame({"y": y_true, "p": y_prob}).sort_values("p", ascending=False).reset_index(drop=True)
    total_pos = float(df["y"].sum())
    n = len(df)
    base_rate = total_pos / max(n, 1)
    points: list[dict[str, float]] = []
    for d in range(1, bins + 1):
        cutoff = max(int(round(n * d / bins)), 1)
        sub = df.iloc[:cutoff]
        frac_pop = cutoff / max(n, 1)
        cum_pos = float(sub["y"].sum())
        cum_gain = cum_pos / max(total_pos, 1.0)
        lift = (cum_pos / max(cutoff, 1)) / max(base_rate, 1e-9)
        points.append(
            {
                "decile_pct": round(frac_pop * 100, 1),
                "cum_gain": round(cum_gain, 4),
                "lift": round(lift, 3),
                "response_rate": round(float(sub["y"].mean()), 4),
            }
        )
    return points


def train_and_evaluate_response_models(
    df: pd.DataFrame,
    segments: np.ndarray,
    config: dict[str, Any],
    *,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Train Logistic Regression, Gradient Boosting, and Segment-Average baseline.

    Includes an explicit leakage audit comparing models WITH vs WITHOUT prior
    `AcceptedCmp1-5` history. Returns None if `Response` column is missing.
    """
    target_col = config["columns"].get("target", "Response")
    if target_col not in df.columns:
        return None

    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int).values
    if len(np.unique(y)) < 2:
        return None

    cmp_history_cols = [c for c in config["columns"].get("campaign_history_cols", []) if c in df.columns]
    exclude_base = {
        "ID",
        "Dt_Customer",
        "Year_Birth",
        target_col,
        "Z_CostContact",
        "Z_Revenue",
        "_reference_date",
        "_tenure_days",
        "segment",
        "confidence",
    }

    all_num = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in exclude_base
    ]
    all_cat = [c for c in ["Education", "Marital_Status"] if c in df.columns]
    strict_num = [c for c in all_num if c not in cmp_history_cols and c != "total_past_campaigns"]

    test_size = float(config.get("response_model", {}).get("test_size", 0.25))
    cv_folds = int(config.get("response_model", {}).get("cv_folds", 5))
    idx_all = np.arange(len(df))
    idx_tr, idx_te = train_test_split(idx_all, test_size=test_size, stratify=y, random_state=seed)
    y_tr, y_te = y[idx_tr], y[idx_te]
    seg_tr, seg_te = segments[idx_tr], segments[idx_te]

    # Baseline: segment-average response rate learned strictly on train split
    global_rate = float(y_tr.mean())
    seg_rates = {
        int(s): float(y_tr[seg_tr == s].mean())
        for s in np.unique(seg_tr)
    }
    prob_seg_te = np.array([seg_rates.get(int(s), global_rate) for s in seg_te], dtype=float)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    models_spec = {
        "logistic_regression": (
            all_num,
            LogisticRegression(C=0.5, max_iter=1000, random_state=seed),
        ),
        "gradient_boosting": (
            all_num,
            HistGradientBoostingClassifier(
                max_depth=3,
                learning_rate=0.05,
                max_iter=120,
                random_state=seed,
            ),
        ),
        "logistic_no_history_ablation": (
            strict_num,
            LogisticRegression(C=0.5, max_iter=1000, random_state=seed),
        ),
    }

    metrics_table: list[dict[str, Any]] = [
        {
            "model": "segment_average_baseline",
            "pr_auc": round(float(average_precision_score(y_te, prob_seg_te)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, prob_seg_te)), 4),
            "brier": round(float(brier_score_loss(y_te, prob_seg_te)), 4),
            "cv_roc_auc": None,
            "top_20pct_lift": next(
                (p["lift"] for p in compute_cumulative_gain(y_te, prob_seg_te) if p["decile_pct"] >= 20),
                1.0,
            ),
        }
    ]

    fitted_pipes: dict[str, Pipeline] = {}
    holdout_probs: dict[str, np.ndarray] = {"segment_average_baseline": prob_seg_te}

    for name, (num_cols, est) in models_spec.items():
        pipe = Pipeline([("prep", _make_response_preprocessor(num_cols, all_cat)), ("clf", est)])
        cv_prob = cross_val_predict(
            pipe, df.iloc[idx_tr][num_cols + all_cat], y_tr, cv=cv, method="predict_proba"
        )[:, 1]
        cv_auc = float(roc_auc_score(y_tr, cv_prob))
        pipe.fit(df.iloc[idx_tr][num_cols + all_cat], y_tr)
        prob_te = pipe.predict_proba(df.iloc[idx_te][num_cols + all_cat])[:, 1]
        pr_ci = _bootstrap_metric_ci(y_te, prob_te, average_precision_score, seed=seed)
        roc_ci = _bootstrap_metric_ci(y_te, prob_te, roc_auc_score, seed=seed)
        gains = compute_cumulative_gain(y_te, prob_te)
        top20_lift = next((p["lift"] for p in gains if p["decile_pct"] >= 20), 1.0)
        metrics_table.append(
            {
                "model": name,
                "pr_auc": round(float(average_precision_score(y_te, prob_te)), 4),
                "pr_auc_ci_low": pr_ci[0],
                "pr_auc_ci_high": pr_ci[1],
                "roc_auc": round(float(roc_auc_score(y_te, prob_te)), 4),
                "roc_auc_ci_low": roc_ci[0],
                "roc_auc_ci_high": roc_ci[1],
                "brier": round(float(brier_score_loss(y_te, prob_te)), 4),
                "cv_roc_auc": round(cv_auc, 4),
                "top_20pct_lift": top20_lift,
            }
        )
        fitted_pipes[name] = pipe
        holdout_probs[name] = prob_te

    # Pick best non-ablation model by PR-AUC (appropriate for ~15% positive rate)
    primary_rows = [
        r for r in metrics_table if r["model"] in ("logistic_regression", "gradient_boosting")
    ]
    best_model_name = max(primary_rows, key=lambda r: r["pr_auc"])["model"]
    best_probs_te = holdout_probs[best_model_name]

    prob_true, prob_pred = calibration_curve(y_te, best_probs_te, n_bins=8, strategy="quantile")
    holdout_df = pd.DataFrame(
        {
            "ID": df.iloc[idx_te]["ID"].values if "ID" in df.columns else idx_te,
            "segment": seg_te,
            "y_true": y_te,
            "p_model": np.round(best_probs_te, 5),
            "p_segment_baseline": np.round(prob_seg_te, 5),
        }
    )

    return {
        "best_model_name": best_model_name,
        "best_pipeline": fitted_pipes[best_model_name],
        "feature_cols": all_num + all_cat,
        "metrics_table": metrics_table,
        "holdout_size": int(len(idx_te)),
        "train_size": int(len(idx_tr)),
        "base_response_rate_holdout": round(float(y_te.mean()), 4),
        "calibration": {
            "mean_pred": [round(float(x), 4) for x in prob_pred],
            "frac_pos": [round(float(x), 4) for x in prob_true],
        },
        "cumulative_gain_model": compute_cumulative_gain(y_te, best_probs_te),
        "cumulative_gain_segment": compute_cumulative_gain(y_te, prob_seg_te),
        "holdout_predictions": holdout_df,
        "leakage_audit": {
            "excluded_columns": sorted(exclude_base),
            "prior_history_columns_included_in_primary": cmp_history_cols,
            "note": (
                "AcceptedCmp1-5 represent earlier campaigns occurring before the latest Response "
                "campaign; we also report `logistic_no_history_ablation` excluding them so reviewers "
                "can judge how much lift comes from recency/RFM/demographics alone."
            ),
        },
    }
