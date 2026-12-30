"""From-scratch step-by-step K-Means implementation for Clustering Theatre."""

from __future__ import annotations

from typing import Literal

import numpy as np


def _pairwise_sq_dists(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Compute squared Euclidean distances `(n_samples, k)`."""
    diff = X[:, None, :] - centers[None, :, :]
    return np.sum(diff * diff, axis=2)


def init_centroids(
    X: np.ndarray,
    k: int,
    *,
    strategy: Literal["kmeans++", "bad_random"] = "kmeans++",
    seed: int = 42,
) -> np.ndarray:
    """Initialise K-Means centroids using k-means++ or intentionally clustered bad random init."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    if k < 1 or k > n:
        raise ValueError(f"k must be in [1, {n}], got {k}")

    if strategy == "bad_random":
        # Pick one point then choose its closest neighbours to illustrate poor init convergence
        first = int(rng.integers(0, n))
        dists = np.sum((X - X[first]) ** 2, axis=1)
        nearest_idx = np.argsort(dists)[:k]
        return X[nearest_idx].copy()

    # Standard k-means++
    centers = np.empty((k, X.shape[1]), dtype=float)
    first = int(rng.integers(0, n))
    centers[0] = X[first]
    for i in range(1, k):
        d2 = np.min(_pairwise_sq_dists(X, centers[:i]), axis=1)
        total = float(d2.sum())
        if total <= 1e-12:
            idx = int(rng.integers(0, n))
        else:
            probs = d2 / total
            idx = int(rng.choice(n, p=probs))
        centers[i] = X[idx]
    return centers


def run_stepwise_kmeans(
    X: np.ndarray,
    k: int,
    *,
    init_strategy: Literal["kmeans++", "bad_random"] = "kmeans++",
    max_iter: int = 25,
    tol: float = 1e-4,
    seed: int = 42,
    initial_centers: np.ndarray | None = None,
) -> dict[str, object]:
    """Run Lloyd's K-Means recording every iteration for step-by-step playback.

    Returns a dictionary containing `labels`, `centers`, `inertia`, `n_iter`,
    and `frames` (each frame has `step`, `phase`, `centers`, `labels`, `inertia`).
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D array.")
    n = X_arr.shape[0]
    rng = np.random.default_rng(seed)

    centers = (
        np.asarray(initial_centers, dtype=float).copy()
        if initial_centers is not None
        else init_centroids(X_arr, k, strategy=init_strategy, seed=seed)
    )
    labels = np.zeros(n, dtype=int)
    frames: list[dict[str, object]] = []
    inertia = float("inf")

    for step in range(max_iter):
        sq_dists = _pairwise_sq_dists(X_arr, centers)
        new_labels = np.argmin(sq_dists, axis=1)
        new_inertia = float(np.sum(sq_dists[np.arange(n), new_labels]))
        frames.append(
            {
                "step": step,
                "phase": "assign",
                "centers": np.round(centers, 4).tolist(),
                "labels": new_labels.tolist(),
                "inertia": round(new_inertia, 4),
            }
        )

        # Update centroids
        new_centers = centers.copy()
        for j in range(k):
            mask = new_labels == j
            if np.any(mask):
                new_centers[j] = X_arr[mask].mean(axis=0)
            else:
                new_centers[j] = X_arr[int(rng.integers(0, n))]

        shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
        centers = new_centers
        labels = new_labels
        inertia = new_inertia

        frames.append(
            {
                "step": step,
                "phase": "update",
                "centers": np.round(centers, 4).tolist(),
                "labels": labels.tolist(),
                "inertia": round(inertia, 4),
            }
        )

        if shift <= tol:
            return {
                "labels": labels,
                "centers": centers,
                "inertia": inertia,
                "n_iter": step + 1,
                "frames": frames,
            }

    return {
        "labels": labels,
        "centers": centers,
        "inertia": inertia,
        "n_iter": max_iter,
        "frames": frames,
    }
