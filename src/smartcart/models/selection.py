"""Model selection sweep, scaling comparison, PCA comparison, and feature ablation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from smartcart.features.engineering import get_clustering_columns
from smartcart.features.pipeline import ScalingMode, build_preprocessor
from smartcart.models.clustering import (
    AlgorithmName,
    compute_clustering_metrics,
    fit_algorithm,
)
from smartcart.models.stability import bootstrap_stability


def compare_algorithms(
    X: np.ndarray,
    k_range: list[int],
    *,
    seed: int = 42,
    hdbscan_min_sizes: list[int] | None = None,
) -> pd.DataFrame:
    """Compare K-Means, Agglomerative, GMM, and HDBSCAN across `k_range`."""
    rows: list[dict[str, Any]] = []
    for algo in ("kmeans", "agglomerative", "gmm"):
        for k in k_range:
            labels, _, extra = fit_algorithm(X, algo, k=k, seed=seed)
            m = compute_clustering_metrics(X, labels)
            rows.append(
                {
                    "algorithm": algo,
                    "k": int(k),
                    **m,
                    "inertia": round(extra["inertia"], 2) if extra["inertia"] is not None else None,
                    "bic": round(extra["bic"], 2) if extra["bic"] is not None else None,
                }
            )

    for mcs in hdbscan_min_sizes or [25, 40, 60]:
        labels, _, _ = fit_algorithm(X, "hdbscan", k=2, seed=seed, min_cluster_size=mcs)
        m = compute_clustering_metrics(X, labels)
        rows.append(
            {
                "algorithm": "hdbscan",
                "k": int(m["n_clusters"]),
                "min_cluster_size": int(mcs),
                **m,
                "inertia": None,
                "bic": None,
            }
        )
    return pd.DataFrame(rows)


def compare_scaling_modes(
    feat_df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    log1p_cols: list[str],
    *,
    k: int = 4,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Empirically compare raw standard, log1p+standard, and robust scaling."""
    results: list[dict[str, Any]] = []
    modes: list[ScalingMode] = ["raw_standard", "log1p_standard", "robust"]
    for mode in modes:
        pipe = build_preprocessor(numeric_cols, categorical_cols, log1p_cols=log1p_cols, mode=mode)
        X = pipe.fit_transform(feat_df[numeric_cols + categorical_cols])
        labels, _, _ = fit_algorithm(X, "kmeans", k=k, seed=seed)
        m = compute_clustering_metrics(X, labels)
        stab = bootstrap_stability(X, labels, "kmeans", k=k, n_runs=12, seed=seed)
        results.append(
            {
                "mode": mode,
                "k": int(k),
                "silhouette": m["silhouette"],
                "davies_bouldin": m["davies_bouldin"],
                "calinski_harabasz": m["calinski_harabasz"],
                "smallest_cluster_share": m["smallest_cluster_share"],
                "bootstrap_ari": stab["ari_mean"],
            }
        )
    return results


def compare_full_vs_pca(
    X_full: np.ndarray,
    *,
    variance_target: float = 0.90,
    k: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare clustering in full scaled feature space vs PCA-reduced space (fixing v1 mismatch)."""
    pca = PCA(n_components=variance_target, random_state=seed)
    X_pca = pca.fit_transform(X_full)
    results: list[dict[str, Any]] = []
    for space, mat in [("full_scaled", X_full), ("pca_90pct", X_pca)]:
        labels, _, _ = fit_algorithm(mat, "kmeans", k=k, seed=seed)
        m = compute_clustering_metrics(mat, labels)
        stab = bootstrap_stability(mat, labels, "kmeans", k=k, n_runs=12, seed=seed)
        results.append(
            {
                "space": space,
                "n_dims": int(mat.shape[1]),
                "silhouette": m["silhouette"],
                "davies_bouldin": m["davies_bouldin"],
                "bootstrap_ari": stab["ari_mean"],
            }
        )
    return {
        "variance_target": float(variance_target),
        "pca_components": int(X_pca.shape[1]),
        "pca_explained_variance": round(float(pca.explained_variance_ratio_.sum()), 4),
        "comparison": results,
    }


def ablate_candidate_features(
    feat_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    mode: ScalingMode = "log1p_standard",
    k: int = 4,
    seed: int = 42,
    min_delta: float = -0.005,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Test whether each optional engineered feature improves bootstrap stability/silhouette."""
    candidates = [
        f["name"]
        for f in config.get("engineered_features", [])
        if not f.get("always_keep", True) and f["name"] in feat_df.columns
    ]
    log1p_cols = config["clustering"]["log1p_cols"]

    base_num, base_cat = get_clustering_columns(feat_df, config, include_candidates=[])
    base_pipe = build_preprocessor(base_num, base_cat, log1p_cols=log1p_cols, mode=mode)
    X_base = base_pipe.fit_transform(feat_df[base_num + base_cat])
    base_labels, _, _ = fit_algorithm(X_base, "kmeans", k=k, seed=seed)
    base_m = compute_clustering_metrics(X_base, base_labels)
    base_stab = bootstrap_stability(X_base, base_labels, "kmeans", k=k, n_runs=10, seed=seed)
    base_score = float(base_stab["ari_mean"]) + 0.5 * float(base_m["silhouette"] or 0.0)

    kept: list[str] = []
    report: list[dict[str, Any]] = []
    for cand in candidates:
        c_num, c_cat = get_clustering_columns(feat_df, config, include_candidates=[cand])
        c_pipe = build_preprocessor(c_num, c_cat, log1p_cols=log1p_cols, mode=mode)
        X_c = c_pipe.fit_transform(feat_df[c_num + c_cat])
        c_labels, _, _ = fit_algorithm(X_c, "kmeans", k=k, seed=seed)
        c_m = compute_clustering_metrics(X_c, c_labels)
        c_stab = bootstrap_stability(X_c, c_labels, "kmeans", k=k, n_runs=10, seed=seed)
        c_score = float(c_stab["ari_mean"]) + 0.5 * float(c_m["silhouette"] or 0.0)
        delta_ari = float(c_stab["ari_mean"]) - float(base_stab["ari_mean"])
        delta_sil = float(c_m["silhouette"] or 0.0) - float(base_m["silhouette"] or 0.0)
        keep = delta_ari >= min_delta and (c_score >= base_score + min_delta)
        if keep:
            kept.append(cand)
        report.append(
            {
                "feature": cand,
                "base_ari": base_stab["ari_mean"],
                "with_ari": c_stab["ari_mean"],
                "delta_ari": round(delta_ari, 4),
                "base_silhouette": base_m["silhouette"],
                "with_silhouette": c_m["silhouette"],
                "delta_silhouette": round(delta_sil, 4),
                "kept": keep,
            }
        )
    return kept, report


def select_best_model(
    comparison_df: pd.DataFrame,
    X: np.ndarray,
    *,
    seed: int = 42,
    bootstrap_runs: int = 15,
    min_cluster_share: float = 0.05,
) -> tuple[AlgorithmName, int, list[dict[str, Any]]]:
    """Rank practical candidates (`k in 3..6`) by stability, separation, and business utility."""
    shortlist: list[dict[str, Any]] = []
    # Keep shortlist interpretable for business personas (k in 3..6)
    candidates = comparison_df[
        (comparison_df["algorithm"].isin(["kmeans", "agglomerative", "gmm"]))
        & (comparison_df["k"].between(3, 6))
        & (comparison_df["smallest_cluster_share"] >= min_cluster_share)
    ].copy()
    if candidates.empty:
        candidates = comparison_df[comparison_df["algorithm"] == "kmeans"].head(4).copy()

    for _, row in candidates.iterrows():
        algo: AlgorithmName = str(row["algorithm"])  # type: ignore[assignment]
        k = int(row["k"])
        labels, _, _ = fit_algorithm(X, algo, k=k, seed=seed)
        stab = bootstrap_stability(X, labels, algo, k=k, n_runs=bootstrap_runs, seed=seed)
        sil = float(row["silhouette"] or 0.0)
        ari = float(stab["ari_mean"])
        # Balanced composite score: stability + separation + mild penalty against overly tiny/many clusters
        composite = 0.55 * ari + 0.45 * max(sil, 0.0)
        shortlist.append(
            {
                "algorithm": algo,
                "k": k,
                "silhouette": round(sil, 4),
                "davies_bouldin": row["davies_bouldin"],
                "calinski_harabasz": row["calinski_harabasz"],
                "smallest_cluster_share": row["smallest_cluster_share"],
                "bootstrap_ari": round(ari, 4),
                "bootstrap_ari_ci_low": stab["ari_ci_low"],
                "bootstrap_ari_ci_high": stab["ari_ci_high"],
                "composite_score": round(composite, 4),
            }
        )

    shortlist.sort(key=lambda d: d["composite_score"], reverse=True)
    best = shortlist[0]
    return best["algorithm"], int(best["k"]), shortlist
