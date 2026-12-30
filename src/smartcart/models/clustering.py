"""Unified wrappers for K-Means, Agglomerative, Gaussian Mixture, and HDBSCAN."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

AlgorithmName = Literal["kmeans", "agglomerative", "gmm", "hdbscan"]


def fit_algorithm(
    X: np.ndarray,
    algorithm: AlgorithmName,
    k: int = 4,
    *,
    seed: int = 42,
    min_cluster_size: int = 30,
) -> tuple[np.ndarray, Any, dict[str, float | None]]:
    """Fit a clustering model and compute internal quality metrics safely."""
    extra: dict[str, float | None] = {"inertia": None, "bic": None}
    if algorithm == "kmeans":
        model = KMeans(n_clusters=k, n_init=20, random_state=seed)
        labels = model.fit_predict(X)
        extra["inertia"] = float(model.inertia_)
    elif algorithm == "agglomerative":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = model.fit_predict(X)
    elif algorithm == "gmm":
        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=5,
            reg_covar=1e-5,
            random_state=seed,
        )
        labels = model.fit_predict(X)
        extra["bic"] = float(model.bic(X))
    elif algorithm == "hdbscan":
        model = HDBSCAN(min_cluster_size=min_cluster_size, copy=True)
        labels = model.fit_predict(X)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    return np.asarray(labels, dtype=int), model, extra


def compute_clustering_metrics(X: np.ndarray, labels: np.ndarray) -> dict[str, float | int | None]:
    """Compute internal clustering scores handling noise (-1) and single-cluster edge cases."""
    n = len(labels)
    noise_mask = labels == -1
    noise_share = float(noise_mask.mean()) if n > 0 else 0.0
    valid_mask = ~noise_mask
    valid_labels = labels[valid_mask]
    unique_valid = np.unique(valid_labels)
    n_clusters = int(len(unique_valid))

    if n_clusters < 2 or int(valid_mask.sum()) <= n_clusters:
        return {
            "n_clusters": n_clusters,
            "noise_share": round(noise_share, 4),
            "smallest_cluster_n": 0,
            "smallest_cluster_share": 0.0,
            "silhouette": None,
            "davies_bouldin": None,
            "calinski_harabasz": None,
        }

    _, counts = np.unique(valid_labels, return_counts=True)
    smallest_n = int(counts.min())
    X_valid = X[valid_mask]
    sil = float(silhouette_score(X_valid, valid_labels))
    db = float(davies_bouldin_score(X_valid, valid_labels))
    ch = float(calinski_harabasz_score(X_valid, valid_labels))

    return {
        "n_clusters": n_clusters,
        "noise_share": round(noise_share, 4),
        "smallest_cluster_n": smallest_n,
        "smallest_cluster_share": round(float(smallest_n / max(n, 1)), 4),
        "silhouette": round(sil, 4),
        "davies_bouldin": round(db, 4),
        "calinski_harabasz": round(ch, 2),
    }


def compute_centroids(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Compute centroid vectors for non-noise clusters sorted by cluster ID."""
    cluster_ids = sorted(int(c) for c in np.unique(labels) if c >= 0)
    return np.vstack([X[labels == c].mean(axis=0) for c in cluster_ids])


def predict_with_centroids(
    X_new: np.ndarray,
    centroids: np.ndarray,
    cluster_ids: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign points to nearest centroid and return `(pred_label, second_label, margin_conf)`."""
    dists = np.linalg.norm(X_new[:, None, :] - centroids[None, :, :], axis=2)
    order = np.argsort(dists, axis=1)
    best_idx = order[:, 0]
    second_idx = order[:, 1] if centroids.shape[0] > 1 else order[:, 0]
    best_d = dists[np.arange(len(X_new)), best_idx]
    second_d = dists[np.arange(len(X_new)), second_idx]
    # Smooth normalized margin in [0, 1] used for live What-If confidence preview
    denom = np.where((best_d + second_d) > 1e-12, best_d + second_d, 1.0)
    margin = np.clip((second_d - best_d) / denom, 0.0, 1.0)
    id_arr = np.asarray(cluster_ids, dtype=int)
    return id_arr[best_idx], id_arr[second_idx], margin
